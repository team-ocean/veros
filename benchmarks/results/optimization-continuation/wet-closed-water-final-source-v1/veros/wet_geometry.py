"""Channel-depth controls and discrete realizations on fixed-size arrays."""


def _conserve_opening_water(prepared, original, target, component_labels):
    """Preserve reference depth plus linear free-surface storage in each basin."""
    import jax
    import jax.numpy as jnp
    from .core.utilities import enforce_boundaries
    from .routines import tracing_context

    old, new = original.variables, target.variables
    labels = component_labels[2:-2, 2:-2].reshape(-1)
    count = labels.size + 1

    def total(field):
        columns = field[2:-2, 2:-2]
        return jax.ops.segment_sum(columns.reshape((labels.size,) + columns.shape[2:]), labels, count)

    old_wet, new_wet = old.maskT[..., -1], new.maskT[..., -1]
    old_area, new_area = old.area_t * old_wet, new.area_t * new_wet
    source_area = total(old_area)
    source_pressure = total(old_area[..., None] * old.psi)
    mean_pressure = source_pressure / jnp.where(source_area > 0, source_area, 1)[:, None]
    base = jnp.where(old_wet[..., None], old.psi, mean_pressure[component_labels]) * new_wet[..., None]
    old_volume = old.area_t * jnp.sum(old.hfacT * old.dzt, axis=2)
    new_volume = new.area_t * jnp.sum(new.hfacT * new.dzt, axis=2)
    pressure_delta = total(old_area[..., None] * old.psi - new_area[..., None] * base)
    target_area = total(new_area)
    correction = prepared._template.settings.grav * total(old_volume - new_volume)[:, None] + pressure_delta
    correction /= jnp.where(target_area > 0, target_area, 1)[:, None]
    pressure = (base + correction[component_labels]) * new_wet[..., None]
    with tracing_context():
        pressure = enforce_boundaries(pressure, prepared._template.settings.enable_cyclic_x)
    height = pressure / prepared._template.settings.grav
    top = new.dzt[-1] * new.hfacT[..., -1]
    valid = jnp.all(jnp.where(new_wet[2:-2, 2:-2, None], top[2:-2, 2:-2, None] + height[2:-2, 2:-2] > 0, True))
    target = prepared.replace_variables(target, psi=pressure, ssh=height[..., new.tau])
    return target, valid


def opening(prepared, carry, opening_m, channel, *, realized, conserve, minimum_fraction, redistribution="domain"):
    import jax.numpy as jnp
    from .core.geometry import bathymetry_geometry
    from .core.numerics import calc_topo_kernel
    from .remapping import remap_carry
    from .routines import tracing_context

    settings, vs = prepared._template.settings, carry.variables
    if redistribution not in ("domain", "components"):
        raise ValueError("redistribution must be 'domain' or 'components'")
    if not settings.enable_partial_cells:
        raise ValueError("Channel controls require enable_partial_cells=True before setup")
    inventories = set(conserve)
    conserve_water = "water" in inventories
    required = {"temp", "salt", "momentum"}
    if inventories not in (required, required | {"water"}):
        raise ValueError("Channel opening requires temp, salt, and momentum conservation")
    if conserve_water and redistribution != "components":
        raise ValueError("Water conservation requires component redistribution")
    if conserve_water and settings.enable_streamfunction:
        raise ValueError("Water conservation requires free-surface pressure")
    if not 0 < minimum_fraction <= 1:
        raise ValueError("minimum_fraction must lie in (0, 1]")

    def compiled_hook(name):
        hook = getattr(prepared.simulation, name, None)
        declaration = prepared.simulation.__dict__.get(name, getattr(type(prepared.simulation), name, None))
        if not callable(hook) or not getattr(declaration, "supports_compilation", False):
            raise ValueError(f"Channel opening requires {name} with supports_compilation=True")
        return hook

    forcing = compiled_hook("rebuild_wet_forcing")
    if isinstance(channel, str):
        with tracing_context():
            channel = compiled_hook("wet_geometry_channel")(prepared._make_state(vs), channel)
    channel = jnp.asarray(channel)
    if channel.shape != (settings.nx, settings.ny) or channel.dtype != jnp.bool_:
        raise ValueError("channel must be a boolean interior mask or a name declared by the setup")
    channel = jnp.pad(channel, ((2, 2), (2, 2))) & (vs.kbot == 0)
    depth = jnp.asarray(opening_m, dtype=vs.dzt.dtype)
    if depth.ndim:
        raise ValueError("opening_m must be a scalar depth in meters")
    valid = jnp.isfinite(depth) & (depth >= 0) & (depth <= jnp.sum(vs.dzt)) & jnp.any(channel)
    depth = jnp.where(valid, depth, 0)
    if realized:
        interfaces = jnp.concatenate((jnp.zeros(1, dtype=depth.dtype), jnp.cumsum(vs.dzt[::-1])))
        # Keep the selected topology: zw and reverse cumulative widths can round differently.
        count = jnp.argmin(abs(interfaces - depth))
    else:
        count = jnp.sum(depth > -vs.zw)
        bottom = jnp.clip(settings.nz - count, 0, settings.nz - 1)
        fraction = (depth + vs.zw[bottom]) / vs.dzt[bottom]
        valid &= (depth == 0) | (fraction >= minimum_fraction)
        depth = jnp.where(valid, depth, 0)
        count = jnp.sum(depth > -vs.zw)
    kbot = jnp.where(channel, jnp.where(count > 0, settings.nz - count + 1, 0), vs.kbot).astype(vs.kbot.dtype)
    target = prepared.replace_variables(carry, kbot=kbot)
    with tracing_context():
        fields = calc_topo_kernel(prepared._make_state(target.variables))
        target = prepared.replace_variables(target, **fields._asdict())
        if realized:
            depth = target.variables.ht
        fields = bathymetry_geometry(prepared._make_state(target.variables), jnp.where(channel, depth, vs.ht))
    target = prepared.replace_variables(target, **fields._asdict())
    component_labels = None
    if redistribution == "components":
        import jax
        from .core.geometry import connected_components

        with tracing_context():
            labels = connected_components(prepared._make_state(target.variables))
        count = settings.nx * settings.ny + 1
        old_wet = vs.maskT[2:-2, 2:-2, -1]
        retained = jax.ops.segment_sum(old_wet.reshape(-1).astype(jnp.int32), labels.reshape(-1), count)
        supplied = retained[labels] > 0
        valid &= jnp.all(~target.variables.maskT[2:-2, 2:-2, -1] | supplied)
        target = jax.tree.map(lambda new, old: jnp.where(valid, new, old), target, carry)
        component_labels = jnp.pad(jax.lax.stop_gradient(labels), ((2, 2), (2, 2)), constant_values=count - 1)
    target = remap_carry(prepared, carry, target, redistribute=True, component_labels=component_labels, forcing=forcing)
    if conserve_water:
        target, surface_valid = _conserve_opening_water(prepared, carry, target, component_labels)
        valid &= surface_valid
        target = jax.tree.map(lambda new, old: jnp.where(valid, new, old), target, carry)
    return target._replace(
        failure_code=jnp.where((carry.failure_code == 0) & ~valid, 6, carry.failure_code),
        failed_iteration=jnp.where((carry.failure_code == 0) & ~valid, vs.itt, carry.failed_iteration),
    )
