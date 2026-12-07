"""Integrate the proposed equations in frozen TKE physics on saved stage data."""

from pathlib import Path
from copy import copy
import hashlib
import json
import shutil
import sys
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "consistent-tke-native-verification-current.json"
proof = json.loads(parent.read_text())
assert proof["status"] == "passed"
native_helper = Path(proof["helper"]["path"])
assert hashlib.sha256(native_helper.read_bytes()).hexdigest() == proof["helper"]["sha256"]
pilot = json.loads((root / "tke-surface-constraint-pilot/result.json").read_text())
directory = root / "consistent-tke-stage-native-islands"
assert not directory.exists()
directory.mkdir()
physics = directory / "physics"
shutil.copytree(root / "tke-surface-constraint-pilot/physics", physics, ignore=shutil.ignore_patterns("__pycache__"))
for name, digest in pilot["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
(physics / "veros/core/consistent_tke.py").write_bytes(native_helper.read_bytes())
tke_path = physics / "veros/core/tke.py"
text = tke_path.read_text()
anchor = (
    "    sol, surface_rhs = surface_constraint_solve(a_tri, b_tri, c_tri, d_tri, water_mask, edge_mask, b_tri_edge)"
)
assert text.count(anchor) == 1
text = text.replace(
    anchor,
    """
    from veros.core.consistent_tke import damped_column
    old_rate = settings.c_eps * vs.sqrttke / vs.mxl
    buoyancy_rate = settings.c_eps * npx.sqrt(npx.maximum(1e-12, vs.Nsqr[..., vs.tau])) / npx.sqrt(2.0)
    damping_rate = npx.maximum(old_rate, buoyancy_rate)
    old_interior = old_rate[2:-2, 2:-2]
    sol, surface_rhs = damped_column(
        a_tri, b_tri - dt_tke * old_interior, c_tri, d_tri, water_mask, edge_mask,
        b_tri_edge - dt_tke * old_interior, dt_tke * damping_rate[2:-2, 2:-2],
    )
""",
)
anchor = "    vs.tke_diss = settings.c_eps / vs.mxl * vs.sqrttke * vs.tke[:, :, :, vs.taup1]"
assert text.count(anchor) == 1
text = text.replace(anchor, "    vs.tke_diss = damping_rate * npx.maximum(vs.tke[:, :, :, vs.taup1], 0.0)")
tke_path.write_text(text)
thermo_path = physics / "veros/core/thermodynamics.py"
text = thermo_path.read_text()
start = text.index("        tke_mask = vs.tke[")
end_line = "        vs.P_diss_adv = update(vs.P_diss_adv, at[2:-2, 2:-2, -1], fxa / fxb)"
end = text.index(end_line, start) + len(end_line)
text = text[:start] + """
        from veros.core.consistent_tke import redistribute
        volume = vs.area_t[2:-2, 2:-2, npx.newaxis] * vs.dzw * vs.maskW[2:-2, 2:-2]
        volume = update(volume, at[..., -1], volume[..., -1] * 0.5)
        work = redistribute(global_sum(fxa), vs.tke[2:-2, 2:-2, :, vs.tau], volume, settings.dt_mom)
        vs.P_diss_adv = update(vs.P_diss_adv, at[2:-2, 2:-2], work)
""" + text[end:]
thermo_path.write_text(text)
sys.path.insert(0, str(physics))

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from veros.state import get_default_state, resize_dimension
from veros.core.tke import integrate_tke_kernel
from veros.core.consistent_tke import redistribute
from veros.routines import tracing_context
from consistent_tke_column_reference import redistribute as reference_allocate, damped_column, limiting_rates

started = time.perf_counter()
output = directory / "result.json"
report = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(pilot["config"], source_directory=directory / "sources"),
    preflight_parent={'path': 'benchmarks/results/optimization-continuation/consistent-tke-stage-native-current/result.json', 'sha256': 'd3c9b214266f764d2ae1b25aa0f803b8044f80af2a43ce2c4471ee47e944110b'},
    changed_physics_files=["veros/core/consistent_tke.py", "veros/core/tke.py", "veros/core/thermodynamics.py"],
    checks=[],
    new_ocean_timesteps=0,
    adopted=False,
    completed_case=False,
    scope="Frozen TKE-stage integration of continuous conservative work allocation and positive updated-"
    "energy damping on saved day-850/851 global data. The actual full timestep and trajectory remain unverified.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    branch = json.loads((root / "tke-interior-branch-decomposition.json").read_text())
    source = Path(branch["failed_expectation_source"]["path"])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == branch["failed_expectation_source"]["sha256"]
    prefix = source.read_text().split("assert abs(remaining_defect) < 0.01 * abs(actual_defect)")[0]
    namespace = dict(__file__=str(source))
    exec(compile(prefix, str(source), "exec"), namespace)
    data, old_results = namespace["data"], namespace["results"]
    settings = namespace["settings"]
    state = get_default_state()
    with state.settings.unlock():
        for name, value in settings.items():
            setattr(state.settings, name, value)
    state.initialize_variables()
    resize_dimension(state, "isle", int(data["base"]["dpsin"].shape[0]))
    core_fields = set(state.variables.fields())

    def variables(label):
        values = copy(state.variables)
        saved = data[label]
        with values.unlock():
            for name in core_fields:
                setattr(values, name, jnp.asarray(saved[name]))
            values.tau, values.taum1, values.taup1 = saved["taum1"], saved["taup1"], saved["tau"]
        return values

    def volume_and_power(saved):
        old = int(saved["taum1"])
        volume = saved["area_t"][2:-2, 2:-2, None] * saved["dzw"] * saved["maskW"][2:-2, 2:-2]
        volume[..., -1] *= 0.5
        active = saved["tke"][2:-2, 2:-2, :-1, old] > 0
        denominator = np.sum(volume[..., :-1] * active) + np.sum(volume[..., -1])
        return volume, float(saved["P_diss_adv"][2, 2, -1] * denominator), denominator

    def integrate(values, power):
        local = copy(state)
        local._variables = copy(values)
        with tracing_context(), local.variables.unlock():
            vs = local.variables
            volume = vs.area_t[2:-2, 2:-2, None] * vs.dzw * vs.maskW[2:-2, 2:-2]
            volume = volume.at[..., -1].multiply(0.5)
            work = redistribute(power, vs.tke[2:-2, 2:-2, :, vs.tau], volume, local.settings.dt_mom)
            vs.P_diss_adv = vs.P_diss_adv.at[2:-2, 2:-2].set(work)
            result = integrate_tke_kernel(local)
            return result.tke[..., vs.taup1], result.tke_diss, result.tke_surf_corr

    column_errors = []
    native_values = {}
    for label in ("base", "plus", "minus"):
        saved = data[label]
        values = variables(label)
        volume, power, denominator = volume_and_power(saved)
        native = jax.jit(integrate)(values, jnp.asarray(power))
        native_values[label] = [np.asarray(value) for value in native]
        old = int(saved["taum1"])
        work = reference_allocate(power, saved["tke"][2:-2, 2:-2, :, old], volume, settings["dt_mom"])[0]
        old_rate = old_results[label]["rate"]
        new_rate = limiting_rates(
            saved["tke"][74, 14, :, old],
            saved["Nsqr"][74, 14, :, old],
            saved["dzt"],
            c_eps=settings["c_eps"],
            minimum=settings["mxl_min"],
        )
        matrix = old_results[label]["operator"] - np.diag(settings["dt_mom"] * old_rate)
        rhs = old_results[label]["rhs"] + settings["dt_mom"] * (saved["P_diss_adv"][74, 14] - work[72, 12])
        raw, correction, info = damped_column(matrix, settings["dt_mom"] * new_rate, rhs)
        expected = raw + old_results[label]["advection"]
        np.testing.assert_allclose(native_values[label][0][74, 14], expected, rtol=1e-10, atol=1e-17)
        np.testing.assert_allclose(
            native_values[label][1][74, 14], new_rate * np.maximum(raw, 0), rtol=1e-10, atol=1e-20
        )
        np.testing.assert_allclose(
            native_values[label][2][74, 14],
            correction * namespace["width"][-1] / settings["dt_mom"],
            rtol=1e-10,
            atol=1e-17,
        )
        column_errors.append(float(np.max(abs(native_values[label][0][74, 14] - expected))))
    report["checks"].append(
        dict(
            name="actual native TKE kernel agrees with independent saved-column reference",
            passed=True,
            max_errors=column_errors,
        )
    )
    save()

    base_variables = variables("base")
    _, zero = jax.jvp(
        lambda z: jax.tree.map(
            lambda value: value + z * jnp.zeros_like(value) if jnp.issubdtype(value.dtype, jnp.inexact) else value,
            base_variables,
        ),
        (jnp.asarray(0.0),),
        (jnp.asarray(1.0),),
    )
    tangent_variables = copy(zero)
    with tangent_variables.unlock():
        for name, value in zero.items():
            if value.dtype != jax.dtypes.float0:
                setattr(tangent_variables, name, jnp.asarray(data["base"]["tangent_" + name]))
    _, power, denominator = volume_and_power(data["base"])
    power_tangent = data["base"]["tangent_P_diss_adv"][2, 2, -1] * denominator

    def ray(z):
        point = jax.tree.map(
            lambda value, derivative: value + z * derivative if jnp.issubdtype(value.dtype, jnp.inexact) else value,
            base_variables,
            tangent_variables,
        )
        return integrate(point, power + z * power_tangent)

    ray = jax.jit(ray)
    value, tangent = jax.jvp(ray, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    samples = []
    for epsilon in (1e-6, 1e-7, 3e-8):
        plus, minus = ray(epsilon), ray(-epsilon)
        ad = np.asarray(tangent[0][74, 14])
        fd = np.asarray((plus[0][74, 14] - minus[0][74, 14]) / (2 * epsilon))
        relative = float(np.linalg.norm(fd - ad) / max(np.linalg.norm(ad), 1e-30))
        samples.append(dict(epsilon=epsilon, relative_column_error=relative))
    assert sum(row["relative_column_error"] < 2e-3 for row in samples) >= 2
    report["checks"].append(dict(name="native modified-stage column finite differences", passed=True, samples=samples))
    report["stage_tangent_column"] = np.asarray(tangent[0][74, 14]).tolist()
    report["stage_primal_column"] = np.asarray(value[0][74, 14]).tolist()
    report["status"] = "passed"
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
