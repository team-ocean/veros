"""Independent Cartesian wet-grid reference from an actual saved checkpoint."""
import numpy as np
from scipy.integrate import solve_ivp


def from_snapshot(a, settings):
    r = (slice(2, -2), slice(2, -2))
    tau, previous = int(a['tau']), int(a['taum1'])
    shape = a['maskT'][r].shape
    nx, ny, nz = shape
    assert nx == 64 and ny in (2,4) and nz == 4
    assert np.all(a['maskT'][r] == 1) and np.all(a['maskW'][r] == 1)
    assert np.all(a['cost'] == 1) and np.all(a['cosu'] == 1)
    assert np.all(a['dxt'] == a['dxt'][2]) and np.all(a['dyt'] == a['dyt'][2])
    h, d = a['dzt'], a['dzw']
    width = d.copy()
    width[-1] /= 2
    dx, dy = float(a['dxt'][2]), float(a['dyt'][2])
    u, v, w = (a[n][..., tau] for n in ('u', 'v', 'w'))
    pre, forcing = {}, {}
    for name in ('temp', 'salt'):
        theta = a[name][..., tau]
        fx = .5 * (theta[1:-2, 2:-2] + theta[2:-1, 2:-2]) * u[1:-2, 2:-2] * a['maskU'][1:-2, 2:-2]
        fy = .5 * (theta[2:-2, 1:-2] + theta[2:-2, 2:-1]) * v[2:-2, 1:-2] * a['maskV'][2:-2, 1:-2]
        fz = np.zeros(shape)
        fz[..., :-1] = .5 * (theta[2:-2, 2:-2, :-1] + theta[2:-2, 2:-2, 1:]) * w[2:-2, 2:-2, :-1]
        tendency = -(fx[1:] - fx[:-1]) / dx - (fy[:, 1:] - fy[:, :-1]) / dy
        tendency -= np.concatenate((fz[..., :1], np.diff(fz, axis=-1)), axis=-1) / h
        predicted = theta[r] + settings['dt_tracer'] * ((1.5 + settings['AB_eps']) * tendency - (.5 + settings['AB_eps']) * a['d' + name][r][..., previous])
        pre[name] = predicted.reshape(-1, nz)
        forcing[name] = a['forc_' + name + '_surface'][r].ravel()
    def stratification(temp, salt):
        n = settings['grav'] * (1.67e-4 * np.diff(temp, axis=-1) - .78e-3 * np.diff(salt, axis=-1)) / d[:-1]
        return np.concatenate((n, n[..., -1:]), axis=-1)
    # Flat-bottom transport projection: occupied tracer transports onto W volumes.
    projected = []
    for velocity, mask in ((u[r], a['maskU'][r]), (v[r], a['maskV'][r])):
        occupied = velocity * mask
        values = np.empty_like(occupied)
        values[..., :-1] = (.5 * occupied[..., 1:] * h[1:] + .5 * occupied[..., :-1] * h[:-1]) / width[:-1]
        values[..., 0] += .5 * occupied[..., 0] * h[0] / width[0]
        values[..., -1] = .5 * occupied[..., -1] * h[-1] / width[-1]
        projected.append(values)
    uw, vw = projected
    assert np.all(vw[:, -1] == 0) and np.all(a['v'][2:-2, 1, :, tau] == 0)
    vsouth = np.concatenate((np.zeros((nx, 1, nz)), vw[:, :-1]), axis=1)
    ww = np.cumsum(-width * ((uw - np.roll(uw, 1, axis=0)) / dx + (vw - vsouth) / dy), axis=-1)
    volume = np.broadcast_to(dx * dy * width, shape).copy()
    q = np.zeros((nx * ny * nz, nx * ny * nz))
    ids = np.arange(q.shape[0]).reshape(shape)
    def transfer(left, right, flux):
        donor, receiver = (left, right) if flux >= 0 else (right, left)
        q[donor, donor] -= abs(flux) / volume.ravel()[donor]
        q[receiver, donor] += abs(flux) / volume.ravel()[receiver]
    for i in range(nx):
        for j in range(ny):
            for level in range(nz):
                transfer(ids[i, j, level], ids[(i + 1) % nx, j, level], uw[i, j, level] * dy * width[level])
                if j + 1 < ny:
                    transfer(ids[i, j, level], ids[i, j + 1, level], vw[i, j, level] * dx * width[level])
                if level + 1 < nz:
                    transfer(ids[i, j, level], ids[i, j, level + 1], ww[i, j, level] * dx * dy)
    flat = lambda values: values.reshape(-1, nz)
    return dict(nx=nx * ny, shape=shape, h=h, d=d, width=width, dx=dx, cross=dy,
                volume=flat(volume), temp=flat(a['temp'][r][..., tau]), salt=flat(a['salt'][r][..., tau]),
                u=flat(u[r]), v=flat(v[r]), vmask=flat(a['maskV'][r]), energy=flat(a['tke'][r][..., tau]),
                bank=flat(a['research_background_energy'][r]), pre=pre, forcing=forcing,
                npre=stratification(pre['temp'], pre['salt']), up=q)


def conditional(data, s, k, cn, limits, method='RK45'):
    nx, ny, nz = data['shape']
    h, d, width, dt = data['h'], data['d'], data['width'], s['dt_mom']
    extra = np.r_[np.full(3, 2e-5), 0.]
    temp = cn(data['pre']['temp'], k + extra, h, d, dt, data['forcing']['temp'])
    reference = data['pre']['salt'][:, :1]
    salt = cn(data['pre']['salt'] - reference, k + extra, h, d, dt, data['forcing']['salt']) + reference
    n = s['grav'] * (1.67e-4 * np.diff(temp, axis=-1) - .78e-3 * np.diff(salt, axis=-1)) / d[:-1]
    n = np.concatenate((n, n[:, -1:]), axis=-1)
    mid = (n + data['npre']) / 2
    grid = k.reshape(nx, ny, nz)
    ku = .5 * (grid + np.roll(grid, -1, axis=0))
    kv = np.zeros_like(grid)
    kv[:, :-1] = .5 * (grid[:, :-1] + grid[:, 1:])
    ku, kv = ku.reshape(-1, nz), kv.reshape(-1, nz)
    u = cn(data['u'], ku, h, d, dt)
    v = cn(data['v'], kv, h, d, dt)
    def stress(velocity, incoming, coefficient, mask=1):
        gradient = np.diff(.5 * (velocity + incoming), axis=-1) / d[:-1]
        return np.concatenate((coefficient[:, :-1] * gradient**2, np.zeros((nx * ny, 1))), axis=-1) * mask
    stress_u = stress(u, data['u'], ku).reshape(nx, ny, nz)
    stress_v = stress(v, data['v'], kv, data['vmask']).reshape(nx, ny, nz)
    south = np.concatenate((np.zeros((nx, 1, nz)), stress_v[:, :-1]), axis=1)
    production = (.5 * (stress_u + np.roll(stress_u, 1, axis=0) + stress_v + south)).reshape(-1, nz)
    transport = data['up'].copy()
    for column in range(nx * ny):
        for level in range(nz - 1):
            c = s['alpha_tke'] * .5 * (k[column, level] + k[column, level + 1]) / h[level + 1]
            left, right = nz * column + level, nz * column + level + 1
            transport[left, left] -= c / width[level]
            transport[left, right] += c / width[level]
            transport[right, right] -= c / width[level + 1]
            transport[right, left] += c / width[level + 1]
    count = nx * ny * nz
    work_n = mid.copy()
    work_n[:, -1] = 0
    gamma = s['c_eps'] * np.sqrt(mid / 2)
    def rhs(t, y):
        energy = y[:count].reshape(-1, nz)
        if np.any(energy < 0):
            raise ValueError('negative energy in independent capped integration')
        root = np.sqrt(energy)
        length = np.maximum(s['mxl_min'], np.minimum(np.sqrt(2 * energy / mid), limits))
        viscosity = np.minimum(s['kappaM_max'], s['c_k'] * length * root)
        damping = s['c_eps'] * root / length
        if s['enable_tke_positive_diffusion']:
            damping = np.maximum(damping, gamma)
        heat = damping * energy
        change = (transport @ energy.ravel()).reshape(-1, nz) + production - viscosity * work_n - heat
        return np.concatenate((change.ravel(), energy.ravel(), viscosity.ravel(), heat.ravel()))
    ode = solve_ivp(rhs, (0, dt), np.r_[data['energy'].ravel(), np.zeros(3 * count)], method=method,
                    rtol=1e-13, atol=1e-17, max_step=dt / 128)
    assert ode.success
    end, mean, target, heat = (ode.y[i * count:(i + 1) * count, -1].reshape(-1, nz) for i in range(4))
    mean, target, heat = mean / dt, target / dt, heat / dt
    path = ode.y[:count].T.reshape(-1, nx * ny, nz)
    free = np.sqrt(2 * path / mid)
    cap = free > limits
    return dict(temp=temp, salt=salt, u=u, v=v, nmid=mid, production=production, transport=transport,
                stress=(stress_u + stress_v).reshape(-1, nz), end=end, mean=mean, target=target, heat=heat,
                ODE_samples=ode.t.size, min_energy=float(path.min()), free_cap_ratio_max=float(np.max(free / limits)),
                actual_length_ratio_max=float(np.max(np.maximum(s['mxl_min'], np.minimum(free, limits)) / limits)),
                cap_active_initial_count=int(np.sum(cap[0])), cap_active_sample_count=int(np.sum(cap)),
                floor_active_initial_count=int(np.sum(free[0] < s['mxl_min'])))
