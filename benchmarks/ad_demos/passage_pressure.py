"""Experimental shared-face hydrostatic quadrature for the linear-EOS passage.

Density is interpreted as an average over each occupied tracer cell. This
candidate does not establish compatibility with the model's energy exchanges
or pressure-dependent equations of state.
"""


def face_average_pressure(rho, thickness_t, thickness_u, thickness_v, layer_tops, *, grav=9.81, rho0=1024.0):
    """Return tracer mean pressure and east/north shared-face pressure jumps.

    Arrays have axes (x, y, z), with z increasing toward the surface. Layer
    tops are common physical heights. Thickness is zero in dry cells. The
    east/north jump arrays retain the input shape with zero outermost faces;
    callers provide halos and apply their velocity masks and horizontal metrics.
    A column containing one wet cell uses a zero density slope.
    """
    import jax.numpy as jnp

    wet = thickness_t > 0
    center = layer_tops - 0.5 * thickness_t
    paired = wet[..., :-1] & wet[..., 1:]
    distance = center[..., 1:] - center[..., :-1]
    secant = jnp.where(paired, (rho[..., 1:] - rho[..., :-1]) / jnp.where(paired, distance, 1), 0)
    pads_below = ((0, 0), (0, 0), (1, 0))
    pads_above = ((0, 0), (0, 0), (0, 1))
    below, above = jnp.pad(secant, pads_below), jnp.pad(secant, pads_above)
    has_below, has_above = jnp.pad(paired, pads_below), jnp.pad(paired, pads_above)
    dz_below, dz_above = jnp.pad(distance, pads_below), jnp.pad(distance, pads_above)
    interior = has_below & has_above
    centered = (dz_above * below + dz_below * above) / jnp.where(interior, dz_above + dz_below, 1)
    slope = jnp.where(interior, centered, jnp.where(has_below, below, above)) * wet

    integral = jnp.cumsum((rho * thickness_t)[..., ::-1], axis=-1)[..., ::-1]
    pressure_top = jnp.concatenate((integral[..., 1:], jnp.zeros_like(integral[..., :1])), axis=-1)

    def average(top, density, gradient, cell_height, face_height):
        return top + density * face_height / 2 + gradient * (
            cell_height * face_height / 4 - face_height**2 / 6
        )

    pressure_t = average(pressure_top, rho, slope, thickness_t, thickness_t) * wet
    hu, hv = thickness_u[:-1], thickness_v[:, :-1]
    pressure_u = average(pressure_top[1:], rho[1:], slope[1:], thickness_t[1:], hu) - average(
        pressure_top[:-1], rho[:-1], slope[:-1], thickness_t[:-1], hu
    )
    pressure_v = average(pressure_top[:, 1:], rho[:, 1:], slope[:, 1:], thickness_t[:, 1:], hv) - average(
        pressure_top[:, :-1], rho[:, :-1], slope[:, :-1], thickness_t[:, :-1], hv
    )
    pressure_u = jnp.pad(pressure_u * (hu > 0), ((0, 1), (0, 0), (0, 0)))
    pressure_v = jnp.pad(pressure_v * (hv > 0), ((0, 0), (0, 1), (0, 0)))
    return tuple(grav / rho0 * pressure for pressure in (pressure_t, pressure_u, pressure_v))
