"""Check the captured native pressure problem against independent sparse solves."""

from pathlib import Path
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
parent_path = root / "geometry-native-pressure-capture-gpu/result.json"
parent = json.loads(parent_path.read_text())
assert parent["status"] == "measured" and len(parent["problems"]) == 1
assert len(parent["endpoint_comparisons"]) == 124 and all(row["bitwise_equal"] for row in parent["endpoint_comparisons"])
for name, digest in parent["provenance"]["source_sha256"].items():
    if not name.endswith("/triage.py"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_FLAGS=parent["config"]["xla_flags"],
                  XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.90",
                  JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from veros.core.external.solvers.scipy_jax import JAXSciPySolver
from veros.routines import tracing_context

assert jax.default_backend() == "gpu" and not jax.config.jax_disable_jit
directory = root / "geometry-native-pressure-actual-problem-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
problem = parent["problems"][0]
assert hashlib.sha256(Path(problem["path"]).read_bytes()).hexdigest() == problem["sha256"]
with np.load(problem["path"]) as arrays:
    data = {name: arrays[name] for name in arrays.files}
offsets = tuple(tuple(int(value) for value in row) for row in data["offsets"])
diagonals = tuple(data["diagonal_" + str(index)] for index in range(len(offsets)))
shape = data["forcing"].shape


def sparse(diags):
    i, j = np.indices(shape)
    rows, columns, entries = [], [], []
    for diagonal, (di, dj) in zip(diags, offsets):
        valid = (i+di >= 0) & (i+di < shape[0]) & (j+dj >= 0) & (j+dj < shape[1])
        rows.extend((i*shape[1]+j)[valid])
        columns.extend(((i+di)*shape[1]+j+dj)[valid])
        entries.extend(diagonal[valid])
    matrix = coo_matrix((entries, (rows, columns)), shape=(np.prod(shape), np.prod(shape))).tocsc()
    matrix.eliminate_zeros()
    return matrix


matrix = sparse(diagonals)
factor = splu(matrix)
raw_rhs = np.where(data["mask"], data["forcing"], data["boundary"])
rhs = raw_rhs * data["scale"]
reference = factor.solve(rhs.ravel())
rng = np.random.default_rng(913)
interior = np.zeros(shape, dtype=bool)
interior[2:-2, 2:-2] = data["mask"][2:-2, 2:-2]
diagonal_directions = tuple(0.02 * diagonal * rng.normal(size=shape) * interior for diagonal in diagonals)
scale_direction = 0.02 * data["scale"] * rng.normal(size=shape) * interior
forcing_direction = 0.02 * data["forcing"] * rng.normal(size=shape)
derivative_rhs = scale_direction * raw_rhs + data["scale"] * np.where(data["mask"], forcing_direction, 0)
expected_tangent = factor.solve(derivative_rhs.ravel() - sparse(diagonal_directions) @ reference)
seed = rng.normal(size=matrix.shape[0])
expected_contraction = float(np.sum(seed.astype(np.longdouble) * expected_tangent.astype(np.longdouble), dtype=np.longdouble))
solver = object.__new__(JAXSciPySolver)
solver._set_coefficients(tuple(jnp.asarray(value) for value in diagonals), offsets, jnp.asarray(data["mask"]), jnp.asarray(data["scale"]))
report = dict(
    status="running", device="gpu", devices=[str(device) for device in jax.devices()], shape=list(shape), problem=problem,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    provenance=collect(dict(setup="captured_pressure", device="gpu", xla_flags=os.environ["XLA_FLAGS"]), source_directory=directory / "sources"),
    checks=[], new_ocean_steps=0, completed_case=False,
    scope="Actual captured native first-step pressure coefficients, forcing, boundary and solution. Check the "
          "CUDA primitive's primal, joint coefficient/preconditioner/forcing JVP and VJP against independent "
          "sparse solves. Perturbations and cotangent are deterministic synthetic directions, not the complete "
          "ocean-control tangent or timestep adjoint seed. This does not clear the trajectory transpose failure.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def check(name, actual, expected, rtol, atol):
    actual, expected = np.asarray(actual), np.asarray(expected)
    report["checks"].append(dict(name=name, passed=bool(np.allclose(actual, expected, rtol=rtol, atol=atol)),
                                 maximum_error=float(np.max(abs(actual-expected))), rtol=rtol, atol=atol))
    save()


save()
try:
    def solve(point):
        coefficients = (tuple(jnp.asarray(value)+point*jnp.asarray(direction) for value, direction in zip(diagonals, diagonal_directions)),
                        jnp.asarray(data["mask"]), jnp.asarray(data["scale"])+point*jnp.asarray(scale_direction))
        forcing = jnp.asarray(data["forcing"]) + point*jnp.asarray(forcing_direction)
        with tracing_context():
            return solver._linear_solve(forcing, jnp.asarray(data["boundary"]), coefficients)

    value, converged = jax.jit(solve)(jnp.asarray(0.0))
    value = np.asarray(value)
    report["native_primal_converged"] = bool(converged)
    report["captured_primal_bitwise_equal"] = bool(np.array_equal(value, data["solution"]))
    check("native captured-RHS primal versus sparse LU", value.ravel(), reference, rtol=1e-7, atol=1e-9)
    check("native captured-RHS primal versus captured solution", value, data["solution"], rtol=1e-7, atol=1e-9)
    assert bool(converged)
    function = lambda point: solve(point)[0]
    _, product = jax.jit(lambda point: jax.jvp(function, (point,), (jnp.ones_like(point),)))(jnp.asarray(0.0))
    tangent = np.asarray(product).ravel()
    check("native captured-RHS JVP versus independent linearized solve", tangent, expected_tangent, rtol=1e-6, atol=1e-9)
    forward = float(np.sum(seed.astype(np.longdouble) * tangent.astype(np.longdouble), dtype=np.longdouble))
    adjoint = float(jax.jit(jax.grad(lambda point: jnp.vdot(jnp.asarray(seed.reshape(shape)), function(point))))(jnp.asarray(0.0)))
    check("native captured-RHS adjoint versus independent contraction", adjoint, expected_contraction, rtol=1e-5, atol=1e-9)
    check("native captured-RHS forward/reverse contraction", forward, adjoint, rtol=1e-5, atol=1e-9)
    report.update(status="measured", jvp_contraction=forward, adjoint_contraction=adjoint,
                  independent_contraction=expected_contraction, all_checks_passed=all(row["passed"] for row in report["checks"]),
                  rhs_norm=float(np.linalg.norm(rhs)), independent_primal_relative_residual=float(np.linalg.norm(matrix @ reference-rhs.ravel())/np.linalg.norm(rhs)),
                  independent_tangent_relative_residual=float(np.linalg.norm(matrix @ expected_tangent-derivative_rhs.ravel()+sparse(diagonal_directions)@reference)/np.linalg.norm(derivative_rhs)))
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
