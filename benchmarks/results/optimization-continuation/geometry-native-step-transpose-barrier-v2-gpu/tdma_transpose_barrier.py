def tdma(a, b, c, d, interior_mask, edge_mask, device=None):
    """Solve masked columns with implicit derivatives of all coefficients."""
    a = jnp.where(interior_mask & ~edge_mask, a, 0)
    b = jnp.where(interior_mask, b, 1)
    c = jnp.where(interior_mask, c, 0).at[..., -1].set(0)
    d = jnp.where(interior_mask, d, 0)

    def matvec(x):
        previous = jnp.concatenate((jnp.zeros_like(x[..., :1]), x[..., :-1]), axis=-1)
        following = jnp.concatenate((x[..., 1:], jnp.zeros_like(x[..., :1])), axis=-1)
        return a * previous + b * x + c * following

    def solve(_, rhs):
        solution = _tdma(a, b, c, rhs, interior_mask, edge_mask, device=device)
        return jnp.where(interior_mask, solution, rhs)

    def transpose_solve(_, rhs):
        lower = jnp.concatenate((jnp.zeros_like(c[..., :1]), c[..., :-1]), axis=-1)
        upper = jnp.concatenate((a[..., 1:], jnp.zeros_like(a[..., :1])), axis=-1)
        lower, diagonal, upper, rhs = jax.lax.optimization_barrier((lower, b, upper, rhs))
        solution = _tdma(lower, diagonal, upper, rhs, interior_mask, edge_mask, device=device)
        return jnp.where(interior_mask, solution, rhs)
    solution = jax.lax.custom_linear_solve(matvec, d, solve, transpose_solve=transpose_solve)
    return jnp.where(interior_mask, solution, 0)
