"""Fixed-geometry CPU pressure intervention for isolated experiments."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
import jax
import jax.numpy as jnp


def install(prepared):
    from veros import runtime_state, runtime_settings

    assert runtime_state.proc_num == 1 and runtime_settings.device == "cpu"
    assert not prepared._template.settings.enable_partial_cells
    solver = prepared._template._linear_solver
    diags, offsets, mask, scale = solver._coefficients
    shape = mask.shape
    matrix = sparse.dia_matrix(
        (np.stack([np.asarray(d).ravel() for d in diags]),
         tuple(-di * shape[1] - dj for di, dj in offsets)),
        shape=(mask.size, mask.size),
    ).T.tocsc()
    factor = splu(matrix)

    def callback(value, transpose=False):
        return factor.solve(np.asarray(value).ravel(), trans="T" if transpose else "N").reshape(shape)

    def matmul(value):
        result = jnp.zeros_like(value)
        for diag, (di, dj) in zip(diags, offsets):
            i0, i1 = max(-di, 0), min(shape[0] - di, shape[0])
            j0, j1 = max(-dj, 0), min(shape[1] - dj, shape[1])
            result = result.at[i0:i1, j0:j1].add(
                diag[i0:i1, j0:j1] * value[i0 + di:i1 + di, j0 + dj:j1 + dj]
            )
        return result

    def normal(operator, rhs):
        return jax.pure_callback(callback, jax.ShapeDtypeStruct(shape, rhs.dtype), rhs)

    def transpose(operator, rhs):
        return jax.pure_callback(
            lambda value: callback(value, transpose=True), jax.ShapeDtypeStruct(shape, rhs.dtype), rhs
        )

    @jax.jit
    def linear_solve(rhs, boundary, coefficients):
        # Coefficients are fixed by the installation checks; geometry derivatives are excluded.
        scaled = jnp.where(mask, rhs, boundary) * scale
        solution = jax.lax.custom_linear_solve(matmul, scaled, solve=normal, transpose_solve=transpose)
        residual = matmul(solution) - scaled
        tolerance = jnp.maximum(1e-8, 100 * jnp.finfo(rhs.dtype).eps * jnp.linalg.norm(scaled))
        converged = jnp.all(jnp.isfinite(solution)) & (jnp.linalg.norm(residual) <= tolerance)
        return solution, converged

    solver._linear_solve = linear_solve
    prepared._compiled_step = jax.jit(jax.checkpoint(prepared._step) if prepared._checkpoint else prepared._step)
    return dict(unknowns=mask.size, matrix_nnz=matrix.nnz, factor_nnz=factor.L.nnz + factor.U.nnz)
