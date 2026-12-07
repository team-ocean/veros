def _set_coefficients(self, matrix_diags, offsets, boundary_mask, rhs_scale):
    import jax
    from jax.scipy.sparse.linalg import bicgstab, gmres
    self._coefficients = (matrix_diags, offsets, boundary_mask, rhs_scale)

    @veros_kernel
    def linear_solve(rhs, boundary_val, coefficients):
        matrix_diags, boundary_mask, rhs_scale = coefficients
        rhs = npx.where(boundary_mask, rhs, boundary_val)

        def matmul(rhs):
            nx, ny = rhs.shape
            res = npx.zeros_like(rhs)
            for diag, (di, dj) in zip(matrix_diags, offsets):
                assert diag.shape == (nx, ny)
                i_s = min(max(di, 0), nx - 1)
                i_e = min(max(nx + di, 1), nx)
                j_s = min(max(dj, 0), ny - 1)
                j_e = min(max(ny + dj, 1), ny)
                i_s_inv = nx - i_e
                i_e_inv = nx - i_s
                j_s_inv = ny - j_e
                j_e_inv = ny - j_s
                res = update_add(res, at[i_s_inv:i_e_inv, j_s_inv:j_e_inv], diag[i_s_inv:i_e_inv, j_s_inv:j_e_inv] * rhs[i_s:i_e, j_s:j_e])
            return res

        def solve(operator, value, transposed):
            solution = jax.pure_callback(_pressure_sparse_lu, jax.ShapeDtypeStruct(value.shape, value.dtype), value, matrix_diags, npx.asarray(offsets, dtype='int32'), npx.asarray(transposed, dtype='int32'))
            jax.debug.callback(_record_pressure_lu, npx.asarray(transposed, dtype='int32'), value, solution, operator(solution) - value, matrix_diags, npx.asarray(offsets, dtype='int32'), ordered=True)
            return solution
        scaled_rhs = rhs * rhs_scale
        linear_solution = jax.lax.custom_linear_solve(matmul, scaled_rhs, solve=lambda operator, value: solve(operator, value, 0), transpose_solve=lambda operator, value: solve(operator, value, 1))
        residual = matmul(linear_solution) - scaled_rhs
        tolerance = npx.maximum(1e-08, 100 * npx.finfo(rhs.dtype).eps * npx.linalg.norm(scaled_rhs))
        converged = npx.all(npx.isfinite(linear_solution)) & (npx.linalg.norm(residual) <= tolerance)
        return (linear_solution, converged)
    self._linear_solve = linear_solve
