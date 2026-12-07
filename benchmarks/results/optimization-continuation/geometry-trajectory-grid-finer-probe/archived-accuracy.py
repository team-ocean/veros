def accuracy(grid_coordinate, forward=False, seed=0):
    import jax
    z = fit.at[2].set(grid_coordinate[0])
    state, params = ocean.controls(response.full(z))
    if not isinstance(state.failure_code, jax.core.Tracer) and int(state.failure_code) in (4, 5, 6):
        checks.metrics.setdefault('grid_accuracy_rejected_controls', []).append(dict(controls=grid_coordinate.tolist(), failure_code=int(state.failure_code)))
        if checks.on_update is not None:
            checks.on_update()
        return jnp.asarray(jnp.inf, dtype=grid_coordinate.dtype)
    return ocean.prepared.grid_reference_error(state, parameters=params, refinement=2, response=response.kind, steps=response.steps, forward=forward, seed=seed)['error']
