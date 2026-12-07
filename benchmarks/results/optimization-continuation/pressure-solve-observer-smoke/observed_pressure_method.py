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

        def solve(operator, value, observation_tag):
            magnitude = npx.max(npx.abs(value))
            scale = npx.where(magnitude > 0, magnitude, 1)
            normalized = value / scale
            tolerance = 10 * npx.finfo(value.dtype).eps
            guess = npx.zeros(value.shape, dtype=value.dtype)
            solution, _ = bicgstab(operator, normalized, x0=guess, tol=tolerance, atol=0, maxiter=10000)
            residual = (operator(scale * solution) - value) / scale
            normalized_norm = npx.linalg.norm(normalized)
            relative_tolerance = npx.maximum(1e-08, 100 * npx.finfo(value.dtype).eps) * normalized_norm
            physical_tolerance = npx.maximum(1e-08 / scale, 100 * npx.finfo(value.dtype).eps * normalized_norm)
            converged = npx.all(npx.isfinite(solution)) & (npx.linalg.norm(residual) <= npx.minimum(relative_tolerance, physical_tolerance))

            def fallback(_):
                return gmres(operator, normalized, x0=guess, tol=tolerance, atol=0, restart=40, maxiter=250, solve_method='incremental')[0]
            observed_solution = scale * jax.lax.cond(converged, lambda _: solution, fallback, None)
            jax.debug.callback(_record_native_pressure_solve, npx.asarray(observation_tag, dtype='int32'), value, observed_solution, operator(observed_solution) - value, converged, scale, npx.linalg.norm(residual), relative_tolerance, physical_tolerance, matrix_diags, boundary_mask, rhs_scale, npx.asarray(offsets, dtype='int32'), ordered=True)
            return observed_solution
        scaled_rhs = rhs * rhs_scale
        linear_solution = jax.lax.custom_linear_solve(matmul, scaled_rhs, solve=lambda operator, value: solve(operator, value, 0), transpose_solve=lambda operator, value: solve(operator, value, 1))
        residual = matmul(linear_solution) - scaled_rhs
        tolerance = npx.maximum(1e-08, 100 * npx.finfo(rhs.dtype).eps * npx.linalg.norm(scaled_rhs))
        converged = npx.all(npx.isfinite(linear_solution)) & (npx.linalg.norm(residual) <= tolerance)
        return (linear_solution, converged)
    self._linear_solve = linear_solve
