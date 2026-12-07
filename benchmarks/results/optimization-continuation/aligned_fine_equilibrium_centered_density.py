"""Use the retained inverse as a checked approximate Newton correction."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np
from scipy import sparse, linalg
from scipy.sparse.linalg import splu
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import ast
import jax
from veros import veros_kernel
from veros.core.operators import numpy as npx, safe_sqrt
from veros.core.density import gsw as g

proof_path = Path(__file__).parent / "gsw-anomaly-accuracy.json"
proof = json.loads(proof_path.read_text())
assert proof["exact_polynomial_identity"] and not proof["production_changed"]
source = Path(proof["producer"]["path"])
assert hashlib.sha256(source.read_bytes()).hexdigest() == proof["producer"]["sha256"]
tree = ast.parse(source.read_text())
function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "centered_rho")
namespace = dict(__name__=__name__, veros_kernel=veros_kernel, npx=npx, safe_sqrt=safe_sqrt, g=g)
exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
original_rho = g.gsw_rho
g.gsw_rho = namespace["centered_rho"]
import jax.numpy as jnp
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.grid_reference import refined_horizontal_origins
from benchmarks.ad_demos.__main__ import write_result
from veros.ocean_response import OceanMap
from fine_sparse_coordinates import build

root = Path(__file__).parent
output = root / "aligned-fine-equilibrium-centered-density.json"
assert not output.exists()
started = time.perf_counter()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(record):
    p = Path(record["path"])
    assert reference(p)["sha256"] == record["sha256"]
    return p


parent = root / "aligned-fine-equilibrium-continuity.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "measured"
with np.load(checked(prior["selected"]["snapshot"])) as data:
    state, inputs = data["state"], data["inputs"]
report = dict(
    status="running",
    phase="setup",
    config=prior["config"],
    parent=reference(parent),
    producer=reference(Path(__file__)),
    provenance=collect(prior["config"], source_directory=root / (output.stem + "-sources")),
    new_ocean_operator_calls=0,
    iterations=[],
    scope="Bounded checked Newton corrections for an algebraically identical centered-density numerical prototype. Every correction and full state residual is recomputed. The original density implementation is restored and separately checked at the resulting state. Production is unchanged, and prototype convergence alone does not clear the original gate.",
)
report["numerical_policy"] = dict(
    name="centered density anomaly",
    proof=dict(path=str(proof_path.resolve()), sha256=hashlib.sha256(proof_path.read_bytes()).hexdigest()),
)
report["production_changed"] = False


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(prior["config"], CASES["closure_equilibrium"])
    settings = dict(ocean.sim.state.settings.items())
    settings.update(
        nx=16,
        ny=20,
        nz=8,
        dt_tracer=10800.0,
        dt_mom=150.0,
        **refined_horizontal_origins(ocean.initial.variables, ocean.sim.state.settings, 2),
    )
    fine = type(ocean.sim)(override=settings)
    fine.setup()
    prepared = fine.prepare_integrator(record_diagnostics=(), checkpoint=True)
    adapter = OceanMap(prepared, {}, lambda c: jnp.zeros(1))
    zero = jnp.zeros_like(inputs)
    layout = json.loads((root / "fine-mode-layout/products.json").read_text())
    with np.load(checked(layout["layout_snapshot"])) as data:
        arrays = {name: data[name] for name in data.files}
    core, embed, lift, kinematic_error, _ = build(layout, arrays)
    matrix_parent = root / "aligned-fine-sparse-verified/products.json"
    matrix = json.loads(matrix_parent.read_text())
    assert matrix["status"] == "passed"
    report["matrix_parent"] = reference(matrix_parent)
    local = sparse.load_npz(checked(matrix["local_matrix"]))
    insertion = sparse.load_npz(checked(matrix["pressure_insertion"]))
    with np.load(checked(matrix["pressure_rows"])) as data:
        pressure = data["rows"]
    factor = splu((sparse.eye(core.size) - local).tocsc())
    images = factor.solve(insertion.toarray(order="F"))
    schur_factor, pivots = linalg.lu_factor(np.eye(pressure.shape[0]) - pressure @ images)
    fields = {r["name"]: r for r in layout["fields"]}

    def part(v, name):
        row = fields[name]
        return v[row["offset"] : row["offset"] + row["size"]].reshape(-1, 3)

    def native(v):
        report["new_ocean_operator_calls"] += 1
        return np.asarray(adapter.product(state, inputs, v, zero))

    def reduced(rhs):
        base = factor.solve(rhs)
        return base + images @ linalg.lu_solve((schur_factor, pivots), pressure @ base)

    def solve(rhs):
        first = native(rhs)
        second = native(first)
        third = native(second)
        y = embed(reduced(third[core]))
        for name in ("temp", "salt", "u", "v"):
            data = part(y, name)
            c = part(third, name)
            data[:, 1] = c[:, 1] + data[:, 0]
            data[:, 2] = c[:, 2] + data[:, 1]
        for name in ("du", "dv", "dtemp", "dsalt"):
            data = part(y, name)
            c = part(third, name)
            data[:, 2] = c[:, 2] + data[:, 1]
            data[:, 0] = c[:, 0] + data[:, 2]
        data = part(y, "w")
        c = part(third, "w")
        data[:, 0] += kinematic_error(third)
        data[:, 1] = c[:, 1] + data[:, 0]
        data[:, 2] = c[:, 2] + data[:, 1]
        data = part(y, "psi")
        c = part(third, "psi")
        data[:, 1] = c[:, 1] + data[:, 0] - np.mean(data[:, 0])
        data[:, 2] = c[:, 2] + data[:, 1] - np.mean(data[:, 1])
        provisional = native(y)
        data = part(y, "dHd")
        c = part(third, "dHd")
        data[:, 1] = c[:, 1] + part(provisional, "dHd")[:, 1]
        data[:, 2] = c[:, 2] + data[:, 1]
        data[:, 0] = c[:, 0] + data[:, 2]
        return rhs + first + second + y

    def residual(x):
        report["new_ocean_operator_calls"] += 1
        return np.asarray(adapter.mapping(x, inputs)) - x

    r = residual(state)
    norm = float(np.max(abs(r)))
    report["initial_residual"] = norm
    report["phase"] = "corrections"
    save()
    for iteration in range(6):
        if norm < 1e-12:
            break
        step = solve(r)
        linear_error = float(np.max(abs(step - native(step) - r)) / max(float(np.max(abs(r))), 1e-30))
        row = dict(iteration=iteration, initial_residual=norm, linear_residual=linear_error, trials=[])
        report["iterations"].append(row)
        save()
        if not np.isfinite(linear_error) or linear_error >= 0.1:
            break
        accepted = False
        for power in range(8):
            trial = state + (0.5**power) * step
            trial_r = residual(trial)
            trial_norm = float(np.max(abs(trial_r)))
            row["trials"].append(dict(scale=0.5**power, residual=trial_norm))
            save()
            if trial_norm < norm:
                state, r, norm = trial, trial_r, trial_norm
                accepted = True
                break
        if not accepted:
            break
        target = root / f"aligned-fine-equilibrium-centered-density-stage-{iteration}.npz"
        np.savez_compressed(target, state=state, inputs=inputs, mapped_state=state + r)
        row["snapshot"] = reference(target)
        report["state_snapshot"] = row["snapshot"]
        save()
    polished = state.copy()
    part(polished, "dHd")[:] = part(state + r, "dHd")[:, 1, None]
    polished_r = residual(polished)
    polished_norm = float(np.max(abs(polished_r)))
    report["energy_history_polish"] = dict(before=norm, after=polished_norm)
    if polished_norm < norm:
        state, r, norm = polished, polished_r, polished_norm
    target = root / "aligned-fine-equilibrium-centered-density-state.npz"
    np.savez_compressed(target, state=state, inputs=inputs, mapped_state=state + r)
    report["state_snapshot"] = reference(target)
    if norm < 1e-12:
        checks = [float(np.max(abs(residual(state)))) for _ in range(2)]
        report["prototype_independent_residuals"] = checks
        assert all(value < 1e-12 for value in checks)
    report.update(root_converged=norm < 1e-12, residual=norm, phase="original_arithmetic_verification")
    save()
    g.gsw_rho = original_rho
    jax.clear_caches()
    original_image = np.asarray(adapter.mapping(state, inputs))
    report["new_ocean_operator_calls"] += 1
    original_norm = float(np.max(abs(original_image - state)))
    original_target = root / "aligned-fine-equilibrium-centered-density-original-state.npz"
    np.savez_compressed(original_target, state=state, inputs=inputs, mapped_state=original_image)
    report["original_state_snapshot"] = reference(original_target)
    report["original_arithmetic_residual"] = original_norm
    report["original_arithmetic_root_verified"] = original_norm < 1e-12
    if original_norm < 1e-12:
        repeated = [float(np.max(abs(np.asarray(adapter.mapping(state, inputs)) - state))) for _ in range(2)]
        report["new_ocean_operator_calls"] += 2
        report["original_independent_residuals"] = repeated
        assert all(value < 1e-12 for value in repeated)
    report.update(status="measured", phase="complete")
except Exception as error:
    import traceback

    report.update(
        status="error", error=dict(type=type(error).__name__, message=str(error)), traceback=traceback.format_exc()
    )
    save()
    raise
save()
print(
    {
        k: v
        for k, v in report.items()
        if k
        in (
            "status",
            "seconds",
            "initial_residual",
            "residual",
            "root_converged",
            "new_ocean_operator_calls",
            "iterations",
        )
    }
)
