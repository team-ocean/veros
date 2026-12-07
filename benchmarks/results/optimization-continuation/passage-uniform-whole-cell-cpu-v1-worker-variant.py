"""Evolve an independently aligned whole-cell realization of the 155 m sill."""

import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from passage_aligned_section_v2 import flux
from passage_anisotropic_finite_cpu_v1 import oracle as partial_oracle
from passage_anisotropic_native_v1 import snapshot
from passage_prescribed_density_runtime_v1 import checked, ref, setup_factory

LD = np.longdouble


def whole_initial(dzt):
    """Integrate the analytic tracer and hydrostatic profiles over the new cells."""
    x = (np.arange(48, dtype=LD) + LD(".5")) * 2500
    y = (np.arange(24, dtype=LD) + LD(".5")) * 5000
    ridge = (x > 60000) & (x < 70000)
    gap = (y > 40000) & (y < 80000)
    depths = np.where(ridge[:, None], 155 * gap[None, :], 800)
    top = np.cumsum(dzt) - 800
    bottom = top - dzt
    wet = bottom >= -depths[..., None]
    nodes, weights = [values.astype(LD) for values in np.polynomial.legendre.leggauss(4)]
    q = np.clip((x[:, None] + 1250 * nodes - 45000) / 40000, 0, 1)
    temp_surface = 10 + ((6*q**5 - 15*q**4 + 10*q**3 - LD("0.5")) * weights).sum(axis=-1) / 2
    gradient = LD(".002")
    beta = LD(".000167")
    mean_z = (top + bottom) / 2
    mean_square = (top**2 + top * bottom + bottom**2) / 3
    offset = temp_surface[:, None, None] - LD("9.85")
    temp = (temp_surface[:, None, None] + gradient * mean_z) * wet
    salt = 35 * wet
    rho = -1024 * beta * (temp - LD("9.85")) * wet
    pressure = LD("9.81") * beta * (offset * mean_z + gradient * mean_square / 2) * wet
    du = -LD("9.81") * beta * (offset[1:] - offset[:-1]) * mean_z * (wet[1:] & wet[:-1]) / 2500
    dv = np.zeros_like(wet[:, 1:], dtype=LD)
    return dict(xt=x, yt=y, dzt=dzt, hfacT=wet.astype(LD), temp=temp, salt=salt, rho=rho, p_hydro=pressure, du=du, dv=dv)


def equivalent(initial, partial, report):
    """Compare exact layer overlap measures and projections at initialization."""
    edges = np.r_[-800, np.cumsum(initial["dzt"]) - 800]
    old = np.arange(-800, 1, 25)
    overlap = np.maximum(0, np.minimum(old[1:, None], edges[None, 1:]) -
        np.maximum(old[:-1, None], edges[None, :-1]))
    wet = initial["hfacT"]

    def project(values, wet_fraction, expected_fraction):
        split = (values * wet_fraction) @ overlap.T
        return np.divide(split, 25 * expected_fraction, out=np.zeros_like(split), where=expected_fraction > 0)

    np.testing.assert_array_equal(wet @ overlap.T, 25 * partial["hfacT"])
    errors = {}
    tolerances = dict(temp=5e-14, salt=0, rho=1e-13, p_hydro=1e-12, du=1e-15, dv=0)
    for name in tolerances:
        if name == "du":
            mask = wet[:-1] * wet[1:]
            old_mask = np.minimum(partial["hfacT"][:-1], partial["hfacT"][1:])
        elif name == "dv":
            mask = wet[:, :-1] * wet[:, 1:]
            old_mask = np.minimum(partial["hfacT"][:, :-1], partial["hfacT"][:, 1:])
        else:
            mask, old_mask = wet, partial["hfacT"]
        np.testing.assert_array_equal(mask @ overlap.T, 25 * old_mask)
        errors[name] = float(np.max(np.abs(project(initial[name], mask, old_mask) - partial[name])))
        assert errors[name] <= tolerances[name], (name, errors[name])
    report["analytic_projected_initial_errors"] = errors


def measure(raw, cuts, relative_tolerance, depth):
    dx, dy = int(raw["dx"]), int(raw["dy"])
    layers = raw["dzt"]
    gap = (raw["yt"] > 40000) & (raw["yt"] < 80000)
    mask = gap[:, None] & (raw["zw"] - layers >= -depth)
    area = dy * layers * mask
    assert area.sum() == depth * 40000
    result = {}
    for cut in cuts:
        (face,) = np.flatnonzero(raw["xu"] == cut)
        np.testing.assert_array_equal(raw["hfacU"][face], mask)
        flow = flux(raw["u"][face].astype(LD) * area / 1e6, tolerance=dict(rtol=1e-12, atol=1e-12))
        wet = raw["surface_wet"][:face + 1]
        delta = raw["surface_pressure_change"][:face + 1]
        storage = (delta[wet].astype(LD)).sum() * (dx * dy) / (75 * LD("9.81") * 1e6)
        assert abs(flow["net"] + storage) <= relative_tolerance * max(flow["eastward"], flow["westward"], abs(storage), 1e-6)
        result[str(cut)] = {**flow, "storage": float(storage)}
    return result


def adapt(prior, output, dzt):
    """Keep the saved native trajectory loop and replace its vertical realization."""
    source = checked(prior["setup_transform"]["prior_factory"]).read_text()
    old_grid = """    layer = LAYER_M / vertical_refinement
    layers = math.ceil(depth_m / layer)
    if depth_m - (layers - 1) * layer < 0.1 * layer:
        raise ValueError('Opening requires at least a ten-percent bottom fraction')"""
    changes = (
        (old_grid, f"    assert depth_m == 155 and vertical_refinement == 2\n    layers = 31\n    layer_thicknesses = {tuple(dzt.tolist())}", 1),
        ("NZ * vertical_refinement", "len(layer_thicknesses)", 2),
        ("npx.full_like(vs.dzt, layer)", "npx.asarray(layer_thicknesses, dtype=vs.dzt.dtype)", 1),
    )
    for before, after, count in changes:
        assert source.count(before) == count, before
        source = source.replace(before, after)
    factory_path = output / "whole_cell_setup.py"
    factory_path.write_text(source)
    factory_ref = ref(factory_path)

    def factory(directory, parent_spec):
        simulation, audit = setup_factory(directory, {**parent_spec, "factory_source": factory_ref})
        def checked_simulation(*args, **kwargs):
            model = simulation(*args, **kwargs)
            validate_grid(model.state, directory)
            return model
        return checked_simulation, audit

    return factory, factory_ref


def bind_trajectory(source, output, factory):
    import passage_anisotropic_coupled_cpu_v1 as previous

    text = checked(source).read_text()
    changes = (
        ("factory = scaled_factory if along else setup_factory", "factory = whole_factory"),
        ("(48, 24 if along else 48, 32, 75)", "(48, 24, 160, 75)"),
        ('    errors = {name:', '    initial["dzt"] = np.asarray(vs.dzt)\n    lane["native_initial"] = snapshot(directory, "initial", initial)\n    errors = {name:'),
        ('expected["hfacT"] * int(vs.dxt[2]) * int(vs.dyt[2]) * int(vs.dzt[0])',
         'expected["hfacT"] * int(vs.dxt[2]) * int(vs.dyt[2]) * expected["dzt"]'),
        ("dz=int(cv.dzt[0]),", "dzt=np.asarray(cv.dzt),"),
    )
    for before, after in changes:
        assert text.count(before) == 1, before
        text = text.replace(before, after)
    path = output / "whole_cell_trajectory.py"
    path.write_text(text)
    namespace = {**vars(previous), "sections": measure, "whole_factory": factory}
    exec(compile(text, str(path), "exec"), namespace)
    return namespace["trajectory"], ref(path)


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

    saved = json.loads(checked(spec["finite_report"]).read_text())
    anchor = spec["depth_m"]
    layers = np.asarray(spec["layer_thickness_m"])
    assert anchor == 155 and layers.sum() == 800 and len(layers) == 160 and np.all(layers > 0)
    initial = whole_initial(layers)
    equivalent(initial, partial_oracle(anchor, 5000), report)
    report["analytic_initial"] = snapshot(output, "analytic-initial", initial)
    prior = saved["depths"][str(anchor)]["along"]
    factory, report["whole_cell_factory"] = adapt(prior, output, layers)
    trajectory, report["whole_cell_trajectory"] = bind_trajectory(saved["transformed_trajectory"], output, factory)
    report["stage"] = "whole_cell_trajectory"
    save()
    lane = report["whole"]
    trajectory(output / "whole", parent_spec, initial, spec, lane, save, along=True, depth=anchor)
    report["native_metric_evidence"] = ref(output / "whole" / "native-vertical-metrics.json")
    assert lane["water_volume_m3"] == prior["water_volume_m3"]
    np.testing.assert_allclose(lane["initial_inventory"], prior["initial_inventory"], rtol=4e-15, atol=0)
    report.update(status="measured", stage="complete")


def main():
    source_root, path, output = (Path(value).resolve() for value in sys.argv[1:])
    spec = json.loads(path.read_text())
    output.mkdir()
    report = dict(status="running", stage="source_verified_by_guard", specification=ref(path), producer=ref(__file__),
        whole={}, AD_calls=0, optimization_calls=0, original_coupled_gate_passes=False)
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
