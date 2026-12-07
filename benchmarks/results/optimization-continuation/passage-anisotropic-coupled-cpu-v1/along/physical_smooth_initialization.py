def smooth_initial_tracers(variables, *, contrast_k=1.0, vertical_gradient=0.002):
    """Use exact averages of the specified compact C2 horizontal front."""
    vs = variables

    def primitive(x):
        t = (x - 45000.0) / 40000.0
        q = jnp.clip(t, 0, 1)
        return 40000.0 * (q ** 6 - 3 * q ** 5 + 2.5 * q ** 4 + jnp.maximum(t - 1, 0)) - x / 2
    anomaly = (primitive(vs.xt + vs.dxt / 2) - primitive(vs.xt - vs.dxt / 2)) / vs.dxt
    values = ORIGINAL_INITIAL_TRACERS(vs, contrast_k=0, vertical_gradient=vertical_gradient)
    values['temp'] = values['temp'] + contrast_k * anomaly[:, None, None, None] * vs.maskT[..., None]
    return values
