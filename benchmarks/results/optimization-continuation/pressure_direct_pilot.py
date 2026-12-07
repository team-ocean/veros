"""Compare fixed global pressure solves without integrating a trajectory."""

from pathlib import Path
import hashlib
import time

from benchmarks.ad_demos.baseline import configure

configure("cpu")

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean


root = Path(__file__).parent / "pressure-direct"
root.mkdir(exist_ok=True)
path = root / "result.json"
assert not path.exists()
config = dict(
    setup="global_4deg", physics="default", mode="study", steps=1,
    spinup_steps=0, neutral_policy="nonstable", ram_checkpoints=16,
    disk_checkpoints=0, device="cpu",
)
started = time.perf_counter()
report = dict(
    status="running", config=config,
    provenance=collect(config, source_directory=root / "sources"),
    probe_source_snapshot=__file__,
    probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    scope="Fixed single-process global pressure matrix; no ocean integration or ten-year derivative claim.",
    measurements=[],
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(path, report)


save()
ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
solver = ocean.prepared._template._linear_solver
assert not ocean.prepared._template.settings.enable_partial_cells
diags, offsets, mask, scale = solver._coefficients
diags = tuple(np.asarray(x) for x in diags)
mask, scale = np.asarray(mask), np.asarray(scale)
shape = mask.shape
flat_offsets = tuple(-di * shape[1] - dj for di, dj in offsets)
matrix = sparse.dia_matrix(
    (np.stack([d.ravel() for d in diags]), flat_offsets),
    shape=(mask.size, mask.size),
).T.tocsc()


def stencil(x):
    out = np.zeros_like(x)
    for diag, (di, dj) in zip(diags, offsets):
        i0, i1 = max(-di, 0), min(shape[0] - di, shape[0])
        j0, j1 = max(-dj, 0), min(shape[1] - dj, shape[1])
        out[i0:i1, j0:j1] += diag[i0:i1, j0:j1] * x[i0 + di:i1 + di, j0 + dj:j1 + dj]
    return out


rng = np.random.default_rng(27)
x = rng.standard_normal(shape)
matvec_error = np.linalg.norm(matrix @ x.ravel() - stencil(x).ravel()) / np.linalg.norm(stencil(x))
assert matvec_error < 1e-14
t = time.perf_counter()
factor = splu(matrix)
report.update(
    shape=shape, unknowns=mask.size, matrix_nnz=matrix.nnz,
    factor_nnz=factor.L.nnz + factor.U.nnz,
    factor_seconds=time.perf_counter() - t,
    stencil_relative_error=matvec_error,
)
coefficients = (tuple(jnp.asarray(d) for d in diags), jnp.asarray(mask), jnp.asarray(scale))
solve = jax.jit(lambda rhs: solver._linear_solve(rhs, jnp.zeros(shape), coefficients))
for name, rhs in (
    ("random", rng.standard_normal(shape)),
    ("smooth", np.sin(np.arange(mask.size).reshape(shape) / 200)),
    ("small_random", 1e-10 * rng.standard_normal(shape)),
):
    rhs = np.where(mask, rhs, 0)
    b = (rhs * scale).ravel()
    t = time.perf_counter()
    direct = factor.solve(b)
    direct_seconds = time.perf_counter() - t
    t = time.perf_counter()
    iterative, converged = jax.block_until_ready(solve(jnp.asarray(rhs)))
    iterative = np.asarray(iterative).ravel()
    first_seconds = time.perf_counter() - t
    t = time.perf_counter()
    jax.block_until_ready(solve(jnp.asarray(rhs)))
    repeat_seconds = time.perf_counter() - t
    def residual(value):
        r = matrix @ value - b
        return dict(
            scaled_relative=float(np.linalg.norm(r) / np.linalg.norm(b)),
            original_relative=float(np.linalg.norm(r / scale.ravel()) / np.linalg.norm(rhs)),
        )
    report["measurements"].append(dict(
        rhs=name, direct=residual(direct), iterative=residual(iterative),
        iterative_status=bool(converged), direct_seconds=direct_seconds,
        iterative_first_seconds=first_seconds, iterative_repeat_seconds=repeat_seconds,
        solution_relative_difference=float(np.linalg.norm(direct - iterative) / np.linalg.norm(direct)),
    ))
    save()

left, right = rng.standard_normal((2, mask.size))
normal, transpose = factor.solve(right), factor.solve(left, trans="T")
report["transpose_check"] = dict(
    residual=float(np.linalg.norm(matrix.T @ transpose - left) / np.linalg.norm(left)),
    dot_relative=float(abs(left @ normal - transpose @ right) / max(abs(left @ normal), abs(transpose @ right), 1e-30)),
)
report["status"] = "measured"
save()
