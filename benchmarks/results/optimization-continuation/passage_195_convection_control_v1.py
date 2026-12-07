"""Prescribe only the archived internal wet-interface convective selector."""

import ast
import copy
import gc
import importlib
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from passage_195_convection_audit_v1 import bind_trajectory
from passage_anisotropic_finite_cpu_v1 import oracle
from passage_prescribed_density_runtime_v1 import checked, ref


def install(source_root, directory, masks, support, provenance):
    import jax.numpy as jnp

    module = importlib.import_module("veros.core.tke")
    source = Path(module.__file__)
    assert source.is_relative_to(source_root)
    assert ref(source)["sha256"] == provenance["source_sha256"]["veros/core/tke.py"]
    original = next(node for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "set_tke_diffusivities")
    changed = copy.deepcopy(original)

    def predicate(function):
        matches = [node for node in ast.walk(function) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute) and node.func.attr == "where"]
        assert len(matches) == 1
        return matches[0]

    control = predicate(changed)
    saved = control.args[0]
    assert ast.unparse(saved) == "vs.Nsqr[..., vs.tau] < 0.0"
    control.args[0] = ast.parse("""
update(vs.Nsqr[..., vs.tau] < 0.0, at[2:-2, 2:-2, :-1], npx.where(
    archived_wet_interfaces, archived_schedule[vs.itt], vs.Nsqr[2:-2, 2:-2, :-1, vs.tau] < 0.0))
""".strip(), mode="eval").body
    restored = copy.deepcopy(changed)
    outer_where = next(node for node in ast.walk(restored) if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute) and node.func.attr == "where" and len(node.args) == 3
        and isinstance(node.args[1], ast.Constant) and node.args[1].value == 1.0)
    outer_where.args[0] = saved
    assert ast.dump(original) == ast.dump(restored)
    override = directory / "prescribed_wet_convection.py"
    tree = ast.fix_missing_locations(ast.Module(body=[changed], type_ignores=[]))
    override.write_text(ast.unparse(tree) + "\n")
    namespace = {**vars(module), "archived_wet_interfaces": jnp.asarray(support), "archived_schedule": jnp.asarray(masks)}
    exec(compile(tree, str(override), "exec"), namespace)
    module.set_tke_diffusivities = namespace["set_tke_diffusivities"]
    return dict(variant=ref(override), original=ref(source), restored_AST_identical=True)


def capture(folder, parent_spec, spec, lane, save, depth, masks, support, expected, trajectory_source):
    effective_changes = []
    rate = spec["background_kappaH_m2_per_s"]

    def record(before, after):
        step = int(before.itt)
        assert step == len(effective_changes)
        live = np.asarray(before.Nsqr[..., before.tau]) < 0
        prescribed = live.copy()
        interior = np.s_[2:-2, 2:-2, :-1]
        prescribed[interior] = np.where(support, masks[step], live[interior])
        assert np.array_equal(np.asarray(after.kappaH), np.where(prescribed, 1.0, rate))
        effective_changes.append(int(np.count_nonzero(live != prescribed)))

    folder.mkdir()
    trajectory, lane["trajectory_source"] = bind_trajectory(trajectory_source, folder / "observed_trajectory.py", record)
    trajectory(folder / "native", parent_spec, oracle(depth, 5000), spec, lane, save, along=True, depth=depth)
    assert len(effective_changes) == lane["steps"] == spec["steps_per_grid"]
    lane["overridden_interface_steps"] = int(sum(effective_changes))
    lane["first_overridden_step"] = next((index + 1 for index, count in enumerate(effective_changes) if count), None)
    if depth == 195:
        assert lane["overridden_interface_steps"] == 0
        with np.load(checked(lane["endpoint"])) as data, np.load(checked(expected["endpoint"])) as original:
            assert set(data.files) == set(original.files)
            lane["baseline_endpoint_bitwise"] = all(data[name].tobytes() == original[name].tobytes() for name in original.files)
        lane["baseline_west_history_bitwise"] = (
            np.asarray(lane["west_flow_sv"]).tobytes() == np.asarray(expected["west_flow_sv"]).tobytes())
        assert lane["baseline_endpoint_bitwise"] and lane["baseline_west_history_bitwise"]
    save()


def run(sources, output, spec, report, save):
    import jax
    from benchmarks.ad_demos.baseline import configure

    configure("cpu")
    import veros
    assert Path(veros.__file__).is_relative_to(sources)
    assert jax.config.x64_enabled and all(device.platform == "cpu" for device in jax.devices())
    parent = json.loads(checked(spec["parent"]).read_text())
    fixed = json.loads(checked(spec["fixed_density_report"]).read_text())
    provenance = parent["provenance"]
    assert provenance["source_sha256"] == fixed["provenance"]["source_sha256"]
    assert jax.__version__ == provenance["versions"]["jax"]
    assert np.__version__ == provenance["versions"]["numpy"]
    parent_spec = json.loads(checked(fixed["specification"]).read_text())
    helper = checked(parent_spec["pressure_helper"])
    parent_spec["pressure_helper"] = ref(sources / "benchmarks/ad_demos" / helper.name)
    assert parent_spec["pressure_helper"]["sha256"] == ref(helper)["sha256"]

    audit = json.loads(checked(spec["activity_decision"]).read_text())
    assert audit["all_endpoints_and_west_histories_bitwise"] and not audit["identical_convective_schedules"]
    observed = json.loads(checked(audit["report"]).read_text())
    baseline = observed["depths"]["195"]
    with np.load(checked(baseline["predicate_history"])) as stored:
        support = stored["wet_support"]
        masks = np.unpackbits(stored["activity"], axis=1, count=support.size).reshape(-1, *support.shape).astype(bool)
    assert masks.shape == (spec["steps_per_grid"], 48, 24, 31) and not masks[:, ~support].any()
    assert int(masks.sum()) == audit["baseline_convective_cell_steps"]
    tangent = json.loads(checked(spec["tangent_report"]).read_text())
    report["override"] = install(sources, output, masks, support, provenance)
    for depth in spec["native_depths_m"]:
        report["stage"] = f"prescribed_wet_convection_{depth:g}m"
        lane = report["depths"][str(depth)] = {}
        save()
        capture(output / report["stage"], parent_spec, spec, lane, save, depth, masks, support,
            baseline, tangent["transformed_trajectory"])
        if depth != 195:
            assert lane["first_overridden_step"] == audit["comparisons"][str(depth)]["first_step"]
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
