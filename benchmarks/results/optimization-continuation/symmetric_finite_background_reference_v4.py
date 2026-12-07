"""Independent current-state finite-background selection and capped moments."""
import numpy as np
from scipy.integrate import solve_ivp
from symmetric_saved_reference_v2 import from_snapshot

def background(data,s,k,cn):
    available=data['bank'];h,d,dt=data['h'],data['d'],s['dt_mom']
    nominal=np.full_like(k,2e-5);nominal[:,-1]=0
    def trial(factor):
        extra=nominal*factor[:,None]
        temp=cn(data['pre']['temp'],k+extra,h,d,dt,data['forcing']['temp'])
        offset=data['pre']['salt'][:,:1]
        salt=cn(data['pre']['salt']-offset,k+extra,h,d,dt,data['forcing']['salt'])+offset
        n=s['grav']*(1.67e-4*np.diff(temp,axis=-1)-.78e-3*np.diff(salt,axis=-1))/d[:-1]
        n=np.concatenate((n,n[:,-1:]),axis=-1);mid=(.5*(data['npre']+n)).astype(np.longdouble)
        return np.longdouble(dt)*extra.astype(np.longdouble)*mid,extra,np.longdouble(dt)*nominal.astype(np.longdouble)*mid
    full,_,_=trial(np.ones(k.shape[0]));funded=np.all(full[:,:-1]<=available[:,:-1],axis=-1)
    lower=np.zeros(k.shape[0]);_,_,capacity=trial(lower)
    assert np.all(available>=0) and np.all(capacity[:,:-1]>0)
    upper=np.minimum(1.,2*np.min(available[:,:-1].astype(np.longdouble)/capacity[:,:-1],axis=-1)).astype(float)
    empty=np.any(available[:,:-1]==0,axis=-1)
    for _ in range(64):
        work,_,_=trial(upper);needs=(~funded)&(~empty)&np.all(work[:,:-1]<=available[:,:-1],axis=-1)
        if not np.any(needs):break
        upper=np.where(needs,np.minimum(1.,2*upper),upper)
    else:raise AssertionError('independent funding bracket not found')
    assert np.all((~needs)|funded|empty)
    for _ in range(64):
        middle=(lower+upper)/2;work,_,_=trial(middle);feasible=np.all(work[:,:-1]<=available[:,:-1],axis=-1)
        lower=np.where(feasible,middle,lower);upper=np.where(feasible,upper,middle)
    factor=np.where(funded,1.,np.where(empty,0.,lower));work,extra,_=trial(factor)
    assert np.all(available-work>=0)
    return extra,factor

def conditional(data, s, k, cn, limits, method='RK45'):
    nx, ny, nz = data['shape']
    h, d, width, dt = data['h'], data['d'], data['width'], s['dt_mom']
    extra,factor=background(data,s,k,cn)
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
    midpoint_u=.5*(u+data['u']);midpoint_v=.5*(v+data['v'])
    gradient_u=np.diff(midpoint_u,axis=-1)/d[:-1];gradient_v=np.diff(midpoint_v,axis=-1)/d[:-1]
    def evolving_production(viscosity):
        grid=viscosity.reshape(nx,ny,nz);instant_u=.5*(grid+np.roll(grid,-1,axis=0));instant_v=np.zeros_like(grid);instant_v[:,:-1]=.5*(grid[:,:-1]+grid[:,1:])
        su=np.concatenate((instant_u.reshape(-1,nz)[:,:-1]*gradient_u**2,np.zeros((nx*ny,1))),axis=-1).reshape(nx,ny,nz)
        sv=(np.concatenate((instant_v.reshape(-1,nz)[:,:-1]*gradient_v**2,np.zeros((nx*ny,1))),axis=-1)*data['vmask']).reshape(nx,ny,nz)
        south=np.concatenate((np.zeros((nx,1,nz)),sv[:,:-1]),axis=1)
        return (.5*(su+np.roll(su,1,axis=0)+sv+south)).reshape(-1,nz)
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
        change = (transport @ energy.ravel()).reshape(-1, nz) + evolving_production(viscosity) - viscosity * work_n - heat
        return np.concatenate((change.ravel(), energy.ravel(), viscosity.ravel(), heat.ravel()))
    ode = solve_ivp(rhs, (0, dt), np.r_[data['energy'].ravel(), np.zeros(3 * count)], method=method,
                    rtol=1e-13, atol=1e-17, max_step=dt / 128)
    assert ode.success
    end, mean, target, heat = (ode.y[i * count:(i + 1) * count, -1].reshape(-1, nz) for i in range(4))
    mean, target, heat = mean / dt, target / dt, heat / dt
    path = ode.y[:count].T.reshape(-1, nx * ny, nz)
    free = np.sqrt(2 * path / mid)
    cap = free > limits
    return dict(background=extra,background_factor=factor,temp=temp, salt=salt, u=u, v=v, nmid=mid, production=production, transport=transport,
                stress=(stress_u + stress_v).reshape(-1, nz), end=end, mean=mean, target=target, heat=heat,
                ODE_samples=ode.t.size, min_energy=float(path.min()), free_cap_ratio_max=float(np.max(free / limits)),
                actual_length_ratio_max=float(np.max(np.maximum(s['mxl_min'], np.minimum(free, limits)) / limits)),
                cap_active_initial_count=int(np.sum(cap[0])), cap_active_sample_count=int(np.sum(cap)),
                floor_active_initial_count=int(np.sum(free[0] < s['mxl_min'])))
