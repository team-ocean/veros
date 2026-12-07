def trajectory(directory, parent_spec, expected, spec, lane, save, *, along, depth):
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos import passage_response

    directory.mkdir()
    factory = whole_factory
    simulation, lane["setup_transform"] = factory(directory, parent_spec)
    module, coupled, _, lane["pressure_transform"] = pressure_variants(directory, parent_spec)
    assert module.prepare_forcing is coupled
    model = simulation(depth_m=depth, refinement=4, vertical_refinement=2, time_refinement=4)
    vs, settings = model.state.variables, model.state.settings
    assert (settings.nx, settings.ny, settings.nz, settings.dt_mom) == (48, 24, 160, 75)
    for name in ("u", "v", "w", "du", "dv", "psi", "surface_taux", "surface_tauy"):
        assert not np.any(np.asarray(getattr(vs, name))), name
    owned = np.s_[2:-2, 2:-2, :]
    initial = {name: np.asarray(getattr(vs, name)[owned + (vs.tau,)]) for name in ("temp", "salt", "rho")}
    initial.update(xt=np.asarray(vs.xt[2:-2]), yt=np.asarray(vs.yt[2:-2]), hfacT=np.asarray(vs.hfacT[owned]))
    update, _ = coupled(model.state)
    initial.update(p_hydro=np.asarray(update.p_hydro[owned]),
        du=np.asarray(update.du[2:-3, 2:-2, :, vs.tau]), dv=np.asarray(update.dv[2:-2, 2:-3, :, vs.tau]))
    initial["dzt"] = np.asarray(vs.dzt)
    lane["native_initial"] = snapshot(directory, "initial", initial)
    errors = {name: float(np.max(np.abs(actual - expected[name]))) for name, actual in initial.items()}
    lane["initial_absolute_errors"] = errors
    assert all(value <= spec["initial_tolerances"][name] for name, value in errors.items())
    volume = np.asarray(vs.area_t[2:-2, 2:-2, None] * vs.dzt * vs.hfacT[owned])
    inventory = np.asarray([np.sum(initial[name] * volume) for name in ("temp", "salt")])
    target_volume = expected["hfacT"] * int(vs.dxt[2]) * int(vs.dyt[2]) * expected["dzt"]
    target_inventory = [np.sum(expected[name] * target_volume) for name in ("temp", "salt")]
    np.testing.assert_allclose(inventory, target_inventory, rtol=4e-15, atol=0)
    lane["initial_inventory"] = inventory.tolist()
    lane["water_volume_m3"] = float(volume.sum())
    assert lane["water_volume_m3"] == float(target_volume.sum())
    density = np.array(vs.rho[..., vs.tau], copy=True)
    first_pressure = np.array(update.p_hydro, copy=True)

    @jax.jit
    def metrics(current):
        cv = current.variables
        u = jnp.max(abs(cv.u[owned + (cv.tau,)]) / cv.dxt[2:-2, None, None])
        v = jnp.max(abs(cv.v[owned + (cv.tau,)]) / cv.dyt[None, 2:-2, None])
        wet = cv.maskW[owned]
        dz = cv.dzt * jnp.where(wet, cv.hfacT[owned], 1)
        w = jnp.max(abs(cv.w[owned + (cv.tau,)]) * wet / dz)
        amounts = [jnp.sum(getattr(cv, name)[owned + (cv.tau,)] * volume) for name in ("temp", "salt")]
        return jnp.asarray([*amounts, jnp.maximum(jnp.maximum(u, v), w) * 75])

    prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
    carry = prepared.pack(model.state)
    lane.update(steps=0, maximum_CFL=0, maximum_inventory_relative_drift=0, west_flow_sv=[])
    save()
    for _ in range(spec["steps_per_grid"]):
        cv = carry.variables
        previous = cv.psi[..., cv.tau]
        carry, _ = prepared.step(carry)
        lane["steps"] += 1
        prepared.check_status(carry)
        cv = carry.variables
        flow = np.asarray(passage_response.diagnostics(cv, refinement=4, dt_seconds=75, previous_pressure=previous))
        numerics = np.asarray(metrics(carry))
        drift = float(np.max(np.abs(numerics[:2] / inventory - 1)))
        cfl = float(numerics[2])
        assert np.isfinite(flow).all() and cfl <= .5 and drift <= 1e-12
        assert abs(flow[2] + flow[4]) <= spec["storage_relative_tolerance"] * max(flow[0], flow[1], abs(flow[4]), 1e-6)
        lane["maximum_CFL"] = max(lane["maximum_CFL"], cfl)
        lane["maximum_inventory_relative_drift"] = max(lane["maximum_inventory_relative_drift"], drift)
        lane["west_flow_sv"].append(flow.tolist())
        if lane["steps"] % 16 == 0:
            save()

    cv = carry.variables
    lane["endpoint_max_density_change_kg_m3"] = float(np.max(np.abs(np.asarray(cv.rho[..., cv.tau]) - density)))
    lane["endpoint_max_hydrostatic_pressure_change_m2_s2"] = float(np.max(np.abs(np.asarray(cv.p_hydro) - first_pressure)))
    assert lane["endpoint_max_density_change_kg_m3"] > 0 and lane["endpoint_max_hydrostatic_pressure_change_m2_s2"] > 0
    inner = np.s_[2:-2, 2:-2]
    endpoint = dict(xu=np.asarray(cv.xu[2:-2]), yt=np.asarray(cv.yt[2:-2]), zw=np.asarray(cv.zw),
        dx=int(cv.dxt[2]), dy=int(cv.dyt[2]), dzt=np.asarray(cv.dzt),
        u=np.asarray(cv.u[owned + (cv.tau,)]), hfacU=np.asarray(cv.hfacU[owned]),
        surface_pressure_change=np.asarray(cv.psi[inner + (cv.tau,)] - previous[inner]),
        surface_wet=np.asarray(cv.maskT[inner + (-1,)]))
    lane["endpoint"] = snapshot(directory, "endpoint-fields", endpoint)
    with np.load(checked(lane["endpoint"])) as data:
        lane["sections"] = sections(data, spec["cuts_m"], spec["storage_relative_tolerance"], depth)
    np.testing.assert_allclose(list(lane["sections"][str(spec["cuts_m"][0])].values()), lane["west_flow_sv"][-1], rtol=0, atol=1e-12)
    save()
