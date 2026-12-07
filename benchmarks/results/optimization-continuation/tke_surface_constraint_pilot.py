"""Test an implicit surface-energy constraint in frozen experimental physics."""

from pathlib import Path
import hashlib
import json
import shutil
import sys
import time
import traceback
import zipfile

root = Path(__file__).resolve().parent
directory = root / "tke-surface-constraint-pilot"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
parent = root / "early-field-frontier/products.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "measured" and prior["trigger_day"] == 4
physics = directory / "physics"
with zipfile.ZipFile(prior["provenance"]["source_snapshot"]) as archive:
    for name, digest in prior["provenance"]["source_sha256"].items():
        contents = archive.read(name)
        assert hashlib.sha256(contents).hexdigest() == digest
        if name.startswith("veros/"):
            target = physics / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(contents)
for name, digest in prior["provenance"]["native_extensions"].items():
    contents = Path(name).read_bytes()
    assert hashlib.sha256(contents).hexdigest() == digest
    (physics / name).write_bytes(contents)
shutil.copyfile("veros/setups/global_4deg/assets.json", physics / "veros/setups/global_4deg/assets.json")

kernel = physics / "veros/core/tke.py"
original = kernel.read_text()
helper = """
@veros_kernel
def surface_constraint_solve(a, b, c, d, water, edge, b_edge):
    original = utilities.solve_implicit(a, b, c, d, water, b_edge=b_edge, edge_mask=edge)
    active = (original[..., -1] < 0) & water[..., -1]
    constrained_a = update(a, at[..., -1], npx.where(active, 0.0, a[..., -1]))
    constrained_b = update(b, at[..., -1], npx.where(active, 1.0, b[..., -1]))
    constrained_d = update(d, at[..., -1], npx.where(active, 0.0, d[..., -1]))
    constrained_edge = update(b_edge, at[..., -1], npx.where(active, 1.0, b_edge[..., -1]))
    sol = utilities.solve_implicit(
        constrained_a, constrained_b, c, constrained_d, water, b_edge=constrained_edge, edge_mask=edge
    )
    lower = npx.where(edge[..., -1], 0.0, a[..., -1])
    diagonal = npx.where(edge[..., -1], b_edge[..., -1], b[..., -1])
    correction = npx.where(active, lower * sol[..., -2] + diagonal * sol[..., -1] - d[..., -1], 0.0)
    return sol, correction

"""
anchor = "@veros_routine\ndef set_tke_diffusivities"
assert original.count(anchor) == 1
patched = original.replace(anchor, helper + anchor)
old_solve = (
    "    sol = utilities.solve_implicit(a_tri, b_tri, c_tri, d_tri, water_mask, b_edge=b_tri_edge, edge_mask=edge_mask)"
)
assert patched.count(old_solve) == 1
patched = patched.replace(
    old_solve,
    "    sol, surface_rhs = surface_constraint_solve(a_tri, b_tri, c_tri, d_tri, water_mask, edge_mask, b_tri_edge)",
)
old_correction = "npx.where(mask, -vs.tke[2:-2, 2:-2, -1, vs.taup1] * 0.5 * vs.dzw[-1] / dt_tke, 0.0)"
assert patched.count(old_correction) == 1
patched = patched.replace(old_correction, "surface_rhs * 0.5 * vs.dzw[-1] / dt_tke")
kernel.write_text(patched)
sys.path.insert(0, str(physics))

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from veros.core.tke import surface_constraint_solve
from veros.routines import tracing_context

started = time.perf_counter()
report = dict(
    status="running",
    config=prior["config"],
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(prior["config"], source_directory=directory / "sources"),
    changed_physics_files=["veros/core/tke.py"],
    adopted=False,
    scope="Experimental implicit surface constraint in the exact archived global physics. Native TDMA "
    "column energy/complementarity/derivative checks precede one saved global timestep. This changes "
    "the surface correction discretization and establishes no ten-year or full-positivity acceptance.",
    checks=[],
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    rng = np.random.default_rng(492)
    nz = 15
    bottom = np.array([[0, 2, 14], [4, 14, 0]])
    water = np.arange(nz) >= bottom[..., None]
    edge = np.arange(nz) == bottom[..., None]
    widths = rng.uniform(25, 180, size=(2, 3, nz))
    conductance = rng.uniform(0.01, 1, size=(2, 3, nz - 1))
    rate = rng.uniform(0.001, 0.1, size=(2, 3, nz))
    lower = np.zeros_like(widths)
    upper = np.zeros_like(widths)
    lower[..., 1:] = -conductance / widths[..., 1:]
    upper[..., :-1] = -conductance / widths[..., :-1]
    diagonal = 1 - lower - upper + rate
    diagonal_edge = diagonal + lower
    rhs = rng.uniform(0.1, 1, size=widths.shape)
    rhs[0, :, -1] = -2
    arrays = tuple(jnp.asarray(a) for a in (lower, diagonal, upper, rhs, water, edge, diagonal_edge))
    with tracing_context():
        solution, correction = surface_constraint_solve(*arrays)
    solution, correction = np.asarray(solution), np.asarray(correction)
    max_residual = 0.0
    energy_error = 0.0
    for i, j in np.ndindex(bottom.shape):
        first = bottom[i, j]
        size = nz - first
        matrix = np.diag(diagonal[i, j, first:])
        matrix[0, 0] = diagonal_edge[i, j, first]
        if size > 1:
            matrix += np.diag(lower[i, j, first + 1 :], -1) + np.diag(upper[i, j, first:-1], 1)
        residual = matrix @ solution[i, j, first:] - rhs[i, j, first:]
        max_residual = max(max_residual, float(np.max(abs(residual[:-1]), initial=0)))
        np.testing.assert_allclose(residual[-1], correction[i, j], rtol=1e-12, atol=1e-14)
        assert solution[i, j, -1] >= 0 and correction[i, j] >= 0
        np.testing.assert_allclose(solution[i, j, -1] * correction[i, j], 0, atol=1e-14)
        balance = np.sum(widths[i, j, first:] * ((1 + rate[i, j, first:]) * solution[i, j, first:] - rhs[i, j, first:]))
        energy_error = max(energy_error, abs(balance - widths[i, j, -1] * correction[i, j]))
    assert max_residual < 1e-12 and energy_error < 1e-10
    pattern = jnp.asarray(rng.normal(size=rhs.shape))

    def column(z):
        with tracing_context():
            return surface_constraint_solve(*arrays[:3], arrays[3] + z * pattern, *arrays[4:])[0]

    tangent = jax.jvp(column, (jnp.asarray(0.0),), (jnp.asarray(1.0),))[1]
    seed = jnp.asarray(rng.normal(size=rhs.shape))
    transpose = jax.vjp(column, jnp.asarray(0.0))[1](seed)[0]
    np.testing.assert_allclose(jnp.vdot(seed, tangent), transpose, rtol=1e-12, atol=1e-12)
    for epsilon in (1e-3, 1e-5):
        np.testing.assert_allclose(tangent, (column(epsilon) - column(-epsilon)) / (2 * epsilon), rtol=1e-8, atol=1e-10)
    report["checks"].append(
        dict(
            name="native column correction energy, complementarity, JVP/VJP/FD",
            passed=True,
            max_interior_residual=max_residual,
            energy_balance_error=energy_error,
        )
    )
    save()

    ocean = ResearchOcean(prior["config"], CASES["perturbation_trajectory"])
    provider = Response(ocean, (2, 3, 6, 7), prior["config"]).finite_provider()
    provider.activate("tangent")
    point = jnp.zeros(4)
    direction = jnp.arange(1, 5, dtype=point.dtype)
    direction /= jnp.linalg.norm(direction)
    template, parameters = provider.controls(point, 0, 0)
    _, (dtangent, _) = jax.jvp(lambda z: provider.controls(z, 0, 0), (point,), (direction,))

    def load(day, label):
        item = next(row for row in prior["snapshots"] if Path(row["path"]).name == f"state-{day}-{label}.npz")
        assert hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() == item["sha256"]
        with np.load(item["path"]) as archive:
            fields = {name: jnp.asarray(archive[name]) for name in template.variables.fields()}
            tangent = (
                {
                    name: jnp.asarray(archive["tangent_" + name])
                    for name, value in dtangent.variables.items()
                    if value.dtype != jax.dtypes.float0
                }
                if label == "base"
                else None
            )
        return ocean.prepared.replace_variables(template, **fields), tangent

    carry, tangent = load(3, "base")
    positive, _ = load(3, "plus")
    negative, _ = load(3, "minus")
    error = (positive.variables.tke - negative.variables.tke) / 2e-5 - tangent["tke"]
    values = {name: jnp.zeros_like(value) for name, value in tangent.items()}
    values["tke"] = values["tke"].at[..., -1, carry.variables.tau].set(error[..., -1, carry.variables.tau])
    surface_seed = ocean.prepared.replace_variables(dtangent, **values)
    next_carry, _ = ocean.prepared.step(carry, parameters=parameters)
    ocean.prepared.check_status(next_carry)
    _, product = provider.tangent_step(
        carry, parameters, surface_seed, {name: jnp.zeros_like(v) for name, v in parameters.items()}
    )
    field = np.asarray(product.variables.tke[2:-2, 2:-2, :, next_carry.variables.tau])
    wet = np.asarray(next_carry.variables.maskW[2:-2, 2:-2]) > 0
    native = json.loads((root / "tke-error-attribution.json").read_text())
    original_group = next(row for row in native["groups"] if row["group"] == "surface_tke")
    norm = float(np.linalg.norm(field[wet]))
    report["surface_seed"] = dict(
        original_output_norm=original_group["output_current_tke_norm"],
        experimental_output_norm=norm,
        ratio=norm / original_group["output_current_tke_norm"],
        worst_saved_location_value=float(field[tuple(original_group["max_output_index"])]),
    )
    assert norm < original_group["output_current_tke_norm"] * 1e-3
    assert np.min(np.asarray(next_carry.variables.tke_surf_corr)[2:-2, 2:-2]) >= -1e-14
    report["checks"].append(dict(name="saved native surface-error amplification reduced by at least 1000", passed=True))
    report["status"] = "passed"
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
