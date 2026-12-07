"""Verify the recovered pressure matrix with native primal and AD products."""

from pathlib import Path
import hashlib
import json
import os
import sys
import time

root = Path(__file__).resolve().parent
device = os.environ.get("VEROS_PRESSURE_DEVICE", "cpu")
assert device in ("cpu", "gpu")
if device == "gpu":
    os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")
from benchmarks.ad_demos.baseline import configure

configure(device)
import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import coo_matrix
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from veros.core.external.solvers.scipy_jax import JAXSciPySolver
from veros.routines import tracing_context

directory = root / ("pressure-lu-oracle-native-" + device)
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
parent = root / "pressure-failure-matrix-audit/result.json"
audit = json.loads(parent.read_text())
problem = Path(audit["problem"]["path"])
assert hashlib.sha256(problem.read_bytes()).hexdigest() == audit["problem"]["sha256"]
started = time.perf_counter()
report = dict(
    status="running", device=device,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(dict(setup="forward_gradient_test", device=device), source_directory=directory / "sources"),
    checks=[], ocean_steps=0,
    scope="Native saved pressure solve, JIT, JVP/VJP and small-RHS derivatives against independent "
    "sparse matrix products on the recovered 4136-coordinate problem. No ocean trajectory claim. Fixed-matrix sparse-LU oracle, not adopted.",
)
write_result(output, report)
with np.load(problem) as data:
    values = {name: data[name] for name in data.files}
offsets = tuple(tuple(int(value) for value in row) for row in values["offsets"])
diags = tuple(values[f"diagonal_{index}"] for index in range(len(offsets)))
shape = values["rhs"].shape
nx, ny = shape
rows, columns, elements = [], [], []
for diag, (di, dj) in zip(diags, offsets):
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    valid = (i + di >= 0) & (i + di < nx) & (j + dj >= 0) & (j + dj < ny)
    rows.extend((i * ny + j)[valid])
    columns.extend(((i + di) * ny + j + dj)[valid])
    elements.extend(diag[valid])
matrix = coo_matrix((elements, (rows, columns)), shape=(nx * ny, nx * ny)).tocsr()
solver = object.__new__(JAXSciPySolver)
solver._set_coefficients(
    tuple(jnp.asarray(value) for value in diags), offsets,
    jnp.asarray(values["boundary_mask"]), jnp.asarray(values["rhs_scale"]),
)
coefficients = (solver._coefficients[0], solver._coefficients[2], solver._coefficients[3])


@jax.jit
def physical_solve(forcing, boundary):
    with tracing_context():
        return solver._linear_solve(forcing, boundary, coefficients)


solution, converged = physical_solve(jnp.asarray(values["forcing"]), jnp.asarray(values["boundary"]))
assert bool(converged)
solution = np.asarray(solution)
residual = float(np.linalg.norm(matrix @ solution.reshape(-1) - values["rhs"].reshape(-1)))
assert residual <= audit["physical_tolerance"]
relative_error = float(np.linalg.norm(solution - values["direct_solution"]) / np.linalg.norm(values["direct_solution"]))
assert relative_error < 1e-7
report["checks"].append(dict(name="physical saved-RHS solve", passed=True, residual=residual, relative_error=relative_error))
direct_solver = object.__new__(JAXSciPySolver)
direct_solver._set_coefficients(
    tuple(jnp.asarray(value) for value in diags), offsets, jnp.ones(shape, dtype=bool), jnp.ones(shape),
)
direct_coefficients = (direct_solver._coefficients[0], direct_solver._coefficients[2], direct_solver._coefficients[3])


@jax.jit
def solve(rhs):
    with tracing_context():
        return direct_solver._linear_solve(rhs, jnp.zeros_like(rhs), direct_coefficients)[0]


rng = np.random.default_rng(823)
expected = rng.normal(size=nx * ny)
direction = matrix @ expected
seed_expected = rng.normal(size=nx * ny)
seed = matrix.T @ seed_expected
point = jnp.asarray(values["rhs"])
for amplitude in (1.0, 1e-100):
    _, product = jax.jvp(solve, (point,), (jnp.asarray(amplitude * direction.reshape(shape)),))
    error = float(np.linalg.norm(np.asarray(product).reshape(-1) / amplitude - expected) / np.linalg.norm(expected))
    assert error < 1e-6, error
    report["checks"].append(dict(name="native JVP", amplitude=amplitude, passed=True, relative_error=error))
_, pullback = jax.vjp(solve, point)
transpose = np.asarray(pullback(jnp.asarray(seed.reshape(shape)))[0]).reshape(-1)
error = float(np.linalg.norm(transpose - seed_expected) / np.linalg.norm(seed_expected))
assert error < 1e-6, error
report["checks"].append(dict(name="native transpose", passed=True, relative_error=error))
report.update(status="passed", seconds=time.perf_counter() - started, devices=[str(value) for value in jax.devices()])
write_result(output, report)
print(json.dumps(dict(status=report["status"], checks=report["checks"], seconds=report["seconds"])))
