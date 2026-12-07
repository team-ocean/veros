"""Measure four-hour finite aperture changes on the matched coupled grids."""

import ast
import gc
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from passage_anisotropic_coupled_cpu_v1 import sections as baseline_sections
from passage_prescribed_density_runtime_v1 import checked, ref

LD = np.longdouble


def occupied(depth, dy):
    x = (np.arange(48, dtype=LD) + LD("0.5")) * 2500
    y = (np.arange(120000 // dy, dtype=LD) + LD("0.5")) * dy
    ridge = (x > 60000) & (x < 70000)
    gap = (y > 40000) & (y < 80000)
    column = np.where(ridge[:, None], depth * gap[None, :], 800)
    top = np.arange(-775, 1, 25, dtype=LD)
    thickness = np.clip(top + column[..., None], 0, 25)
    return x, y, top, thickness


def oracle(depth, dy):
    x, y, top, thickness = occupied(depth, dy)
    wet = thickness > 0
    nodes, weights = [value.astype(LD) for value in np.polynomial.legendre.leggauss(4)]
    q = np.clip((x[:, None] + 1250 * nodes - 45000) / 40000, 0, 1)
    anomaly = ((6*q**5 - 15*q**4 + 10*q**3 - LD("0.5")) * weights).sum(axis=-1) / 2
    gradient = LD("0.002")
    intercept = 10 + anomaly[:, None, None]
    temp = (intercept + gradient * (top - thickness / 2)) * wet
    salt = 35 * wet
    beta = LD("0.000167")
    rho = -1024 * beta * (temp - LD("9.85")) * wet

    def mean_pressure(offset, height):
        lower = top - height
        first = (top + lower) / 2
        second = (top**2 + top * lower + lower**2) / 3
        return LD("9.81") * beta * (offset * first + gradient * second / 2)

    pressure = mean_pressure(intercept - LD("9.85"), thickness) * wet
    hu = np.minimum(thickness[:-1], thickness[1:])
    hv = np.minimum(thickness[:, :-1], thickness[:, 1:])
    # The vertical contribution to pressure is identical across a shared face.
    du = -LD("9.81") * beta * (intercept[1:] - intercept[:-1]) * (top - hu / 2) * (hu > 0) / 2500
    dv = np.zeros_like(hv)
    return dict(xt=x, yt=y, hfacT=thickness / 25, temp=temp, salt=salt, rho=rho, p_hydro=pressure, du=du, dv=dv)


def sections(raw, cuts, relative_tolerance, depth):
    if depth == 175:
        return baseline_sections(raw, cuts, relative_tolerance)
    from passage_aligned_section_v2 import flux

    x, y, dz = raw["xu"], raw["yt"], int(raw["dz"])
    dx, dy = int(raw["dx"]), int(raw["dy"])
    open_y = (y > 40000) & (y < 80000)
    height = np.clip(raw["zw"] + depth, 0, dz)
    area = dy * open_y[:, None] * height
    assert area.sum() == depth * 40000
    result = {}
    for cut in cuts:
        (face,) = np.flatnonzero(x == cut)
        np.testing.assert_allclose(raw["hfacU"][face], area / (dy * dz), rtol=0, atol=2e-15)
        flow = flux(raw["u"][face].astype(LD) * area / 1e6, tolerance=dict(rtol=1e-12, atol=1e-12))
        storage = (raw["surface_pressure_change"][:face + 1].astype(LD) *
            raw["surface_wet"][:face + 1]).sum() * (dx * dy) / (75 * LD("9.81") * 1e6)
        assert abs(flow["net"] + storage) <= relative_tolerance * max(flow["eastward"], flow["westward"], abs(storage), 1e-6)
        result[str(cut)] = {**flow, "storage": float(storage)}
    return result


def finite_trajectory(spec, output):
    """Reuse the verified integration loop with the depth and initial checks changed."""
    source = checked(spec["previous_worker"])
    module = ast.parse(source.read_text())
    original = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "trajectory")
    text = ast.get_source_segment(source.read_text(), original)
    preflight = next(node for node in ast.walk(original) if isinstance(node, ast.If)
        and ast.unparse(node.test) == "lane['steps'] == 1 and along")
    lines = text.splitlines()
    start, end = preflight.lineno - original.lineno, preflight.end_lineno - original.lineno + 1
    del lines[start:end]
    text = "\n".join(lines)
    changes = (
        ("*, along):", "*, along, depth):"),
        ("model = simulation(refinement=", "model = simulation(depth_m=depth, refinement="),
        ("[97359750000000, 372050000000000]", "target_inventory"),
        ("np.testing.assert_allclose(inventory, target_inventory, rtol=4e-15, atol=0)",
         """target_volume = expected["hfacT"] * int(vs.dxt[2]) * int(vs.dyt[2]) * int(vs.dzt[0])
    target_inventory = [np.sum(expected[name] * target_volume) for name in ("temp", "salt")]
    np.testing.assert_allclose(inventory, target_inventory, rtol=4e-15, atol=0)
    lane["initial_inventory"] = inventory.tolist()
    lane["water_volume_m3"] = float(volume.sum())
    assert lane["water_volume_m3"] == float(target_volume.sum())"""),
        ('sections(data, spec["cuts_m"], spec["storage_relative_tolerance"])',
         'sections(data, spec["cuts_m"], spec["storage_relative_tolerance"], depth)'),
    )
    for before, after in changes:
        assert text.count(before) == 1, before
        text = text.replace(before, after)
    transformed = output / "finite_trajectory.py"
    transformed.write_text(text + "\n")
    import passage_anisotropic_coupled_cpu_v1 as previous
    namespace = {**vars(previous), "sections": sections}
    exec(compile(text, str(transformed), "exec"), namespace)
    return namespace["trajectory"], ref(transformed)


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
    old_helper = checked(parent_spec["pressure_helper"])
    parent_spec["pressure_helper"] = ref(sources / "benchmarks/ad_demos" / old_helper.name)
    assert parent_spec["pressure_helper"]["sha256"] == ref(old_helper)["sha256"]

    baseline = json.loads(checked(spec["baseline_report"]).read_text())
    for name in ("square", "along"):
        with np.load(checked(baseline[name]["endpoint"])) as data:
            assert sections(data, spec["cuts_m"], spec["storage_relative_tolerance"], 175) == baseline[name]["sections"]
    for name, dy, key in (("square", 2500, "square_initial"), ("along", 5000, "initial_oracle")):
        expected = oracle(175, dy)
        with np.load(checked(spec[key])) as old:
            for field, value in expected.items():
                np.testing.assert_allclose(value, old[field], rtol=0, atol=spec["initial_tolerances"][field])
    report["baseline_sections_and_independent_oracle_verified"] = True
    trajectory, report["transformed_trajectory"] = finite_trajectory(spec, output)
    for depth in spec["depths_m"]:
        depth_rows = report["depths"][str(depth)] = {}
        for name, dy in (("square", 2500), ("along", 5000)):
            report["stage"] = f"{depth}_{name}"
            lane = depth_rows[name] = {}
            save()
            trajectory(output / report["stage"], parent_spec, oracle(depth, dy), spec, lane, save, along=name == "along", depth=depth)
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
