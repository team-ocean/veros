def whole_initial(dzt, depth):
    """Integrate the analytic tracer and hydrostatic profiles over the new cells."""
    x = (np.arange(48, dtype=LD) + LD(".5")) * 2500
    y = (np.arange(24, dtype=LD) + LD(".5")) * 5000
    ridge = (x > 60000) & (x < 70000)
    gap = (y > 40000) & (y < 80000)
    depths = np.where(ridge[:, None], depth * gap[None, :], 800)
    top = np.cumsum(dzt) - 800
    bottom = top - dzt
    wet = bottom >= -depths[..., None]
    nodes, weights = [values.astype(LD) for values in np.polynomial.legendre.leggauss(4)]
    q = np.clip((x[:, None] + 1250 * nodes - 45000) / 40000, 0, 1)
    temp_surface = 10 + ((6*q**5 - 15*q**4 + 10*q**3 - LD("0.5")) * weights).sum(axis=-1) / 2
    gradient = LD(".002")
    beta = LD(".000167")
    mean_z = (top + bottom) / 2
    mean_square = (top**2 + top * bottom + bottom**2) / 3
    offset = temp_surface[:, None, None] - LD("9.85")
    temp = (temp_surface[:, None, None] + gradient * mean_z) * wet
    salt = 35 * wet
    rho = -1024 * beta * (temp - LD("9.85")) * wet
    pressure = LD("9.81") * beta * (offset * mean_z + gradient * mean_square / 2) * wet
    du = -LD("9.81") * beta * (offset[1:] - offset[:-1]) * mean_z * (wet[1:] & wet[:-1]) / 2500
    dv = np.zeros_like(wet[:, 1:], dtype=LD)
    return dict(xt=x, yt=y, dzt=dzt, hfacT=wet.astype(LD), temp=temp, salt=salt, rho=rho, p_hydro=pressure, du=du, dv=dv)
