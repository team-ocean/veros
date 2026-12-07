"""Audit the native binary convective-diffusivity selections at the failed aperture."""

import gc
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from passage_anisotropic_finite_cpu_v1 import oracle, sections
from passage_anisotropic_native_v1 import snapshot
from passage_prescribed_density_runtime_v1 import checked, ref


def bind_trajectory(source, destination, record):
    import passage_anisotropic_coupled_cpu_v1 as previous

    text = checked(source).read_text()
    old = "        cv = carry.variables\n        flow = np.asarray("
    assert text.count(old) == 1
    text = text.replace(old, "        cv = carry.variables\n        record(before, cv)\n        flow = np.asarray(")
    assert text.count("        previous = cv.psi[..., cv.tau]") == 1
    text = text.replace("        previous = cv.psi[..., cv.tau]", "        before = cv\n        previous = cv.psi[..., cv.tau]")
    destination.write_text(text)
    namespace = {**vars(previous), "sections": sections, "record": record}
    exec(compile(text, str(destination), "exec"), namespace)
    return namespace["trajectory"], ref(destination)


def capture(folder, parent_spec, source, spec, lane, expected, save, depth, baseline):
    activity, lowest = [], []
    first_change = []
    wet_support = None

    def record(before, after):
        nonlocal wet_support
        index = int(before.itt)
        assert index == len(activity)
        nsqr = np.asarray(before.Nsqr[..., before.tau])
        sign = nsqr < 0
        actual = np.asarray(after.kappaH)
        np.testing.assert_array_equal(actual, np.where(sign, 1.0, spec["background_kappaH_m2_per_s"]))
        mask = np.asarray(before.maskT[2:-2, 2:-2])
        internal = mask[..., :-1] & mask[..., 1:]
        values = nsqr[2:-2, 2:-2, :-1]
        assert np.isfinite(values[internal]).all()
        current = sign[2:-2, 2:-2, :-1] & internal
        packed = np.packbits(current.ravel())
        if wet_support is None:
            wet_support = internal
        assert np.array_equal(internal, wet_support)
        if baseline is not None and not first_change and not np.array_equal(packed, baseline[index]):
            other = np.unpackbits(baseline[index], count=current.size).reshape(current.shape).astype(bool)
            for x, y, z in np.argwhere(current != other):
                first_change.append(dict(step=index + 1, index=[int(i) for i in (x, y, z)],
                    physical_face_m=[float(before.xt[x + 2]), float(before.yt[y + 2]), float(before.zw[z])],
                    current_Nsqr_s_minus_2=float(values[x, y, z]),
                    baseline_convective=bool(other[x, y, z]), trial_convective=bool(current[x, y, z])))
        activity.append(packed)
        lowest.append(float(np.min(np.abs(values[internal]))))

    folder.mkdir()
    trajectory, lane["trajectory_source"] = bind_trajectory(source, folder / "observed_trajectory.py", record)
    trajectory(folder / "native", parent_spec, oracle(depth, 5000), spec, lane, save, along=True, depth=depth)
    assert len(activity) == lane["steps"] == spec["steps_per_grid"]
    with np.load(checked(lane["endpoint"])) as data, np.load(checked(expected["endpoint"])) as original:
        lane["replay_fields_bitwise"] = {name: data[name].tobytes() == original[name].tobytes() for name in original.files}
        assert set(data.files) == set(original.files) and all(lane["replay_fields_bitwise"].values())
    assert np.asarray(lane["west_flow_sv"]).tobytes() == np.asarray(expected["west_flow_sv"]).tobytes()
    lane["west_history_bitwise"] = True
    array = np.asarray(activity)
    lane["predicate_history"] = snapshot(folder, "convective-selection", dict(activity=array,
        wet_support=wet_support, minimum_abs_Nsqr=lowest))
    assert Path(lane["predicate_history"]["path"]).stat().st_size <= spec["budget"]["maximum_mask_archive_bytes_per_trial"]
    lane["first_changed_wet_inputs"] = first_change
    save()
    return array


def run(sources, output, spec, report, save):
    import jax
    from benchmarks.ad_demos.baseline import configure

    configure("cpu")
    import veros
    assert Path(veros.__file__).is_relative_to(sources)
    assert jax.config.x64_enabled and all(device.platform == "cpu" for device in jax.devices())
    parent = json.loads(checked(spec["parent"]).read_text())
    fixed = json.loads(checked(spec["fixed_density_report"]).read_text())
    assert parent["provenance"]["source_sha256"] == fixed["provenance"]["source_sha256"]
    assert jax.__version__ == parent["provenance"]["versions"]["jax"]
    assert np.__version__ == parent["provenance"]["versions"]["numpy"]
    parent_spec = json.loads(checked(fixed["specification"]).read_text())
    original_helper = checked(parent_spec["pressure_helper"])
    parent_spec["pressure_helper"] = ref(sources / "benchmarks/ad_demos" / original_helper.name)
    assert parent_spec["pressure_helper"]["sha256"] == ref(original_helper)["sha256"]

    reference = json.loads(checked(spec["finite_report"]).read_text())
    diagnostic = json.loads(checked(spec["tangent_report"]).read_text())
    expected = {"195": reference["depths"]["195"]["along"],
        "194.9": diagnostic["ordinary"]["194.9"], "195.1": diagnostic["ordinary"]["195.1"]}
    baseline = None
    for depth in spec["native_depths_m"]:
        report["stage"] = f"convection_activity_{depth:g}m"
        lane = report["depths"][str(depth)] = {}
        save()
        bits = capture(output / report["stage"], parent_spec, diagnostic["transformed_trajectory"], spec,
            lane, expected[str(depth)], save, depth, baseline)
        if baseline is None:
            baseline = bits
        jax.clear_caches()
        gc.collect()
    report.update(status="measured", stage="complete")


def main():
    source_root, path, output = (Path(value).resolve() for value in sys.argv[1:])
    spec = json.loads(path.read_text())
    output.mkdir()
    report = dict(status="running", stage="source_verified_by_guard", specification=ref(path), producer=ref(__file__),
        depths={}, AD_calls=0, optimization_calls=0, original_coupled_gate_passes=False)
    began = time.monotonic()

    def save():
        report["seconds"] = time.monotonic() - began
        pending = output / "result.tmp"
        pending.write_text(json.dumps(report, indent=2) + "\n")
        pending.replace(output / "result.json")

    try:
        run(source_root, output, spec, report, save)
    except Exception as error:
        report.update(status="failed", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
