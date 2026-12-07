"""Audit the saved geometry's native pressure products against sparse LU."""

from pathlib import Path
from types import SimpleNamespace
import ast
import gc
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
parent_path = root / "geometry-inverse-transpose-localization-gpu/result.json"
parent = json.loads(parent_path.read_text())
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
directory = root / "geometry-native-pressure-transpose-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
frame = next(row["arrays"] for row in parent["tangents"] if row["boundary"] == 0)
with Path(frame["path"]).open("rb") as stream:
    assert hashlib.file_digest(stream, "sha256").hexdigest() == frame["sha256"]
names = ("hu", "hv", "dxu", "dxt", "dyu", "dyt", "cosu", "cost")
with np.load(frame["path"]) as arrays:
    values = {name: arrays["value_" + name] for name in names}
    direction = {name: arrays["tangent_" + name] for name in names}
    wet = arrays["value_hfacT"] > 0
shape = values["hu"].shape
settings = SimpleNamespace(nx=shape[0]-4, ny=shape[1]-4, grav=9.81, dt_mom=1800.0, dt_tracer=86400.0,
                           enable_streamfunction=False, enable_cyclic_x=True)
dimensions = dict(xt=settings.nx, xu=settings.nx, yt=settings.ny, yu=settings.ny, zt=wet.shape[-1], zw=wet.shape[-1])


def state(point, module):
    variables = {name: module.asarray(values[name]) + point * module.asarray(direction[name]) for name in names}
    variables["maskT"] = module.asarray(wet)
    return SimpleNamespace(settings=settings, dimensions=dimensions, variables=SimpleNamespace(**variables))


def update(array, index, value):
    array = array.copy()
    array[index] = value
    return array


class Index:
    def __getitem__(self, index):
        return index


def sparse(diagonals, offsets):
    nx, ny = shape
    i, j = np.indices(shape)
    rows, columns, entries = [], [], []
    for diagonal, (di, dj) in zip(diagonals, offsets):
        valid = (i + di >= 0) & (i + di < nx) & (j + dj >= 0) & (j + dj < ny)
        rows.extend((i * ny + j)[valid])
        columns.extend(((i + di) * ny + j + dj)[valid])
        entries.extend(diagonal[valid])
    matrix = coo_matrix((entries, (rows, columns)), shape=(nx*ny, nx*ny)).tocsc()
    matrix.eliminate_zeros()
    return matrix


report = dict(
    status="running", device="gpu", devices=[str(device) for device in jax.devices()], shape=list(shape), frame=frame,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    provenance=collect(dict(setup="saved_geometry_pressure", device="gpu", xla_flags=os.environ["XLA_FLAGS"]), source_directory=directory / "sources"),
    checks=[], new_ocean_steps=0, completed_case=False,
    scope="Native CUDA pressure assembly, Jacobi scaling, solve, JVP and VJP on the saved 4136-coordinate initial "
          "geometry and its actual geometry-control direction. Reconstruct fixed wet masks from positive saved "
          "partial-cell fractions. Independent NumPy execution of the original assembly supplies a complex-step "
          "operator derivative and sparse-LU linearized solution. Forcing and cotangent are synthetic, so this "
          "does not test the failing timestep's actual pressure call or accept its trajectory transpose.",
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
    assembly = ast.parse(Path("veros/core/external/poisson_matrix.py").read_text())
    functions = [node for node in assembly.body if isinstance(node, ast.FunctionDef)
                 and node.name in ("assemble_poisson_matrix", "assemble_pressure_matrix")]
    solver_tree = ast.parse(Path("veros/core/external/solvers/scipy_jax.py").read_text())
    cls = next(node for node in solver_tree.body if isinstance(node, ast.ClassDef) and node.name == "JAXSciPySolver")
    wrap = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_assemble_poisson_matrix")
    wrap.decorator_list = []
    namespace = dict(npx=np, update=update, at=Index(),
                     allocate=lambda dimensions, axes, fill=0, **kwargs: np.full(shape, fill, dtype=complex))
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions+[wrap], type_ignores=[])), "numpy-native-pressure-assembly", "exec"), namespace)
    diags, offsets, _ = namespace["_assemble_poisson_matrix"](state(0.0, np))
    complex_diags, complex_offsets, _ = namespace["_assemble_poisson_matrix"](state(1e-20j, np))
    assert offsets == complex_offsets
    matrix = sparse([value.real for value in diags], offsets)
    derivative = sparse([value.imag / 1e-20 for value in complex_diags], offsets)
    assert np.linalg.norm(derivative.data) > 0
    solver = object.__new__(JAXSciPySolver)
    native_diags, native_offsets, _ = solver._assemble_poisson_matrix(state(jnp.asarray(0.0), jnp))
    assert tuple(offsets) == tuple(native_offsets)
    for index, (actual, expected) in enumerate(zip(native_diags, diags)):
        check("native operator diagonal " + str(index), actual, expected.real, rtol=1e-13, atol=1e-20)
    coefficients = solver.geometry_coefficients(state(jnp.asarray(0.0), jnp))
    solver._set_coefficients(coefficients[0], offsets, coefficients[1], coefficients[2])
    rng = np.random.default_rng(813)
    reference = rng.normal(size=matrix.shape[0])
    rhs = matrix @ reference
    rhs_direction = matrix @ rng.normal(size=matrix.shape[0])
    seed = rng.normal(size=matrix.shape[0])
    factor = splu(matrix)
    expected_tangent = factor.solve(rhs_direction - derivative @ reference)
    expected_contraction = float(np.sum(seed.astype(np.longdouble) * expected_tangent.astype(np.longdouble), dtype=np.longdouble))

    def solve(point):
        coefficients = solver.geometry_coefficients(state(point, jnp))
        forcing = jnp.asarray(rhs.reshape(shape)) + point * jnp.asarray(rhs_direction.reshape(shape))
        with tracing_context():
            return solver._linear_solve(forcing, forcing, coefficients)

    value, converged = jax.jit(solve)(jnp.asarray(0.0))
    jax.block_until_ready(value)
    report["native_primal_converged"] = bool(converged)
    check("native primal versus independent solution", np.asarray(value).ravel(), reference, rtol=1e-7, atol=1e-9)
    assert bool(converged)
    function = lambda point: solve(point)[0]
    _, product = jax.jit(lambda point: jax.jvp(function, (point,), (jnp.ones_like(point),)))(jnp.asarray(0.0))
    tangent = np.asarray(product).ravel()
    check("native geometry JVP versus independent linearized solve", tangent, expected_tangent, rtol=1e-6, atol=1e-9)
    forward = float(np.sum(seed.astype(np.longdouble) * tangent.astype(np.longdouble), dtype=np.longdouble))
    jax.clear_caches()
    gc.collect()
    adjoint = float(jax.jit(jax.grad(lambda point: jnp.vdot(jnp.asarray(seed.reshape(shape)), function(point))))(jnp.asarray(0.0)))
    check("native geometry adjoint versus independent contraction", adjoint, expected_contraction, rtol=1e-5, atol=1e-9)
    check("native geometry forward/reverse contraction", forward, adjoint, rtol=1e-5, atol=1e-9)
    report.update(status="measured", jvp_contraction=forward, adjoint_contraction=adjoint,
                  independent_contraction=expected_contraction,
                  independent_tangent_relative_residual=float(np.linalg.norm(matrix @ expected_tangent - rhs_direction + derivative @ reference) / np.linalg.norm(rhs_direction)),
                  all_checks_passed=all(row["passed"] for row in report["checks"]))
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
