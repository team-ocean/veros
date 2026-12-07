"""Fixed physical observations for the separate vertical-grid accuracy study."""


def vertical_widths(reference, coordinate):
    """Vary positive widths at fixed count and total depth."""
    import jax.numpy as jnp

    widths = reference * jnp.exp(0.15 * coordinate * jnp.linspace(-1, 1, reference.size))
    return widths * jnp.sum(reference) / jnp.sum(widths)


def regional_areas(variables, settings, boxes):
    """Integrate spherical cell intersections with fixed longitude/latitude boxes.

    Boxes contain west, east, south and north in degrees. Longitude intervals
    may cross the usual 180-degree seam and must span at most 360 degrees.
    Arrays exclude halos and have shape (region, nx, ny).
    """
    import jax.numpy as jnp

    if not settings.coord_degree:
        raise ValueError("Fixed spherical regions require degree coordinates")
    vs = variables
    width = vs.dxt[2:-2] / settings.degtom
    west = vs.xu[2:-2] - width
    north = vs.yu[2:-2]
    south = north - vs.dyt[2:-2] / settings.degtom
    result = []
    for left, right, bottom, top in boxes:
        if not 0 < right - left <= 360 or not -90 <= bottom < top <= 90:
            raise ValueError("Regions require positive longitude span and valid latitude bounds")
        start = (west - left) % 360
        span = right - left
        overlap = jnp.maximum(jnp.minimum(start + width, span) - start, 0)
        overlap += jnp.maximum(jnp.minimum(start + width - 360, span) - jnp.maximum(start - 360, 0), 0)
        lower, upper = jnp.maximum(south, bottom), jnp.minimum(north, top)
        latitude = jnp.where(upper > lower, jnp.sin(jnp.deg2rad(upper)) - jnp.sin(jnp.deg2rad(lower)), 0)
        result.append(settings.radius**2 * jnp.deg2rad(overlap)[:, None] * latitude[None, :])
    return jnp.stack(result)


def depth_profiles(values, thickness, areas, depth_edges):
    """Integrate column reconstructions on fixed depth intervals below the surface.

    Cell arrays have shape (nx, ny, nz, ...), ordered bottom to surface.
    ``areas`` contains fixed region/cell intersections. Depth edges increase
    from zero and cover every wet column. Optional trailing histories are
    independent. Returned profiles follow shallow-to-deep interval order.
    """
    import jax.numpy as jnp
    from veros.remapping import remap_cell_averages

    depth = jnp.sum(thickness, axis=2)
    edges = jnp.asarray(depth_edges, dtype=thickness.dtype)
    occupied = jnp.minimum(depth[..., None], edges[1:]) - jnp.minimum(depth[..., None], edges[:-1])
    target = occupied[..., ::-1]
    mapped = remap_cell_averages(values, thickness, target, axis=2)
    volume = areas[..., None] * target[None, ...]
    extra = (1,) * (values.ndim - 3)
    weights = volume.reshape(volume.shape + extra)
    inventory = jnp.sum(mapped[None, ...] * weights, axis=(1, 2))
    denominator = jnp.sum(volume, axis=(1, 2))
    profiles = inventory / jnp.where(denominator > 0, denominator, 1).reshape(denominator.shape + extra)
    return dict(profiles=profiles[:, ::-1], volume=denominator[:, ::-1], inventory=inventory[:, ::-1])


def observe(carry, areas, depth_edges):
    """Return regional temperature and salinity on the same physical intervals."""
    import jax.numpy as jnp

    vs = carry.variables
    thickness = (vs.dzt * vs.hfacT)[2:-2, 2:-2]
    return jnp.stack(
        [
            depth_profiles(getattr(vs, name)[2:-2, 2:-2, :, vs.tau], thickness, areas, depth_edges)["profiles"]
            for name in ("temp", "salt")
        ]
    )


def fixed_salinity_conductance(simulation, reference_surface_width):
    """Retain the reference restoring conductance in this zero-control grid study.

    The stock global setup encodes its conductance as top-cell width / 30 days.
    Research salinity-flux controls must remain zero for this study. RefinedGeometry
    installs its own corresponding reference-width ratio on the fine model.
    """
    from veros import veros_routine

    original = simulation.set_forcing

    @veros_routine(supports_compilation=True)
    def forcing(state):
        original(state)
        vs = state.variables
        vs.forc_salt_surface *= reference_surface_width / vs.dzt[-1]

    simulation.set_forcing = forcing
