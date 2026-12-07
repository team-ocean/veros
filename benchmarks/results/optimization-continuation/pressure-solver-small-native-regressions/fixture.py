@pytest.fixture
def solver_state(cyclic, problem):
    state = get_default_state()
    settings = state.settings

    with settings.unlock():
        settings.nx = 32
        settings.ny = 24
        settings.nz = 1

        settings.dt_tracer = 1800
        settings.dt_mom = 1800

        settings.enable_cyclic_x = cyclic
        settings.enable_streamfunction = problem == "streamfunction"

    state.initialize_variables()
    resize_dimension(state, "isle", 1)

    vs = state.variables

    with vs.unlock():
        vs.dxt = 10e3 * np.ones(settings.nx + 4)
        vs.dxu = 10e3 * np.ones(settings.nx + 4)

        vs.dyt = 10e3 * np.ones(settings.ny + 4)
        vs.dyu = 10e3 * np.ones(settings.ny + 4)

        vs.hur = 1.0 / np.linspace(500, 2000, settings.nx + 4)[:, None] * np.ones((settings.nx + 4, settings.ny + 4))
        vs.hvr = 1.0 / np.linspace(500, 2000, settings.ny + 4)[None, :] * np.ones((settings.nx + 4, settings.ny + 4))
        vs.hu = 1.0 / vs.hur
        vs.hv = 1.0 / vs.hvr

        vs.cosu = np.ones(settings.ny + 4)
        vs.cost = np.ones(settings.ny + 4)

        boundary_mask = np.ones((settings.nx + 4, settings.ny + 4), dtype="bool")
        boundary_mask[:, :2] = 0
        boundary_mask[10:14, 10:14] = 0

        if settings.enable_streamfunction:
            vs.isle_boundary_mask = boundary_mask

        maskT = np.zeros((settings.nx + 4, settings.ny + 4, settings.nz), dtype="bool")

        if settings.enable_cyclic_x:
            maskT[:, 2:-2, 0] = boundary_mask[:, 2:-2]
        else:
            maskT[2:-2, 2:-2, 0] = boundary_mask[2:-2, 2:-2]

        vs.maskT = maskT

    return state
