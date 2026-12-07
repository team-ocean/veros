"""Native-stencil vertical-bank transport coupled through midpoint energy means."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.linalg import expm

B = Path(__file__).resolve().parent
SP = B/'native-wbank-transport-column-v1-specification.json'
SPEC = json.loads(SP.read_text())
OUT = B/'native-wbank-transport-column-v1.json'
ARCHIVE = B/'native-wbank-transport-column-v1.npz'
assert not OUT.exists() and not ARCHIVE.exists()
START = time.perf_counter()
report = dict(status='running',cases=[],column_steps=0,matrix_moments=0,continuous_rhs_calls=0,native_steps=0,AD_calls=0)


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path']) == item,item['path']
    return Path(item['path'])


def transport(kappa,alpha):
    conductance = alpha*(kappa[:-1]+kappa[1:])/(2*h[1:])
    q = np.zeros((4,4))
    for i,c in enumerate(conductance):
        q[i,i] -= c/width[i]
        q[i,i+1] += c/width[i]
        q[i+1,i] += c/width[i+1]
        q[i+1,i+1] -= c/width[i+1]
    return q


def moments(energy,production,loss,q,dt):
    report['matrix_moments'] += 1
    assert report['matrix_moments'] <= SPEC['budget']['maximum_matrix_moments']
    generator = np.zeros((9,9))
    generator[:4,:4] = dt*(q-np.diag(loss))
    generator[:4,8] = dt*production
    generator[4:8,:4] = np.eye(4)
    output = expm(generator)@np.r_[energy,np.zeros(4),1.]
    return output[:4],output[4:8]


def cn(field,kappa,dt):
    m = np.eye(4)
    for i,c in enumerate(.5*dt*kappa[:-1]/d[:-1]):
        m[i,i] += c/h[i]
        m[i,i+1] -= c/h[i]
        m[i+1,i] -= c/h[i+1]
        m[i+1,i+1] += c/h[i+1]
    return np.linalg.solve(m,(2*np.eye(4)-m)@field)


def buoyancy(state):
    n = settings['grav']*(constants['betaT']*np.diff(state[0])-constants['betaS']*np.diff(state[1]))/d[:-1]
    assert np.min(n) > 0
    return np.r_[n,n[-1]]


def rates(n):
    a = settings['c_k']*np.sqrt(2/n)
    gamma = settings['c_eps']*np.sqrt(n/2)
    return a,gamma,gamma+np.r_[a[:-1]*n[:-1],0.]


def trial(before,kappa,alpha,dt):
    after = before.copy()
    after[:4] = np.stack([cn(x,kappa,dt) for x in before[:4]])
    nmid = .5*(before[5]+buoyancy(after))
    a,gamma,loss = rates(nmid)
    midpoint_velocity = .5*(before[2:4]+after[2:4])
    production = np.r_[kappa[:-1]*np.sum((np.diff(midpoint_velocity,axis=1)/d[:-1])**2,axis=0),0.]
    q = transport(kappa,alpha)
    endpoint,mean = moments(before[4],production,loss,q,dt)
    after[4],after[5] = endpoint,buoyancy(after)
    return a*mean,after,np.stack((kappa,nmid,gamma,mean,production,q@mean))


def step(before,alpha,dt):
    report['column_steps'] += 1
    assert report['column_steps'] <= SPEC['budget']['maximum_column_steps']
    kappa = rates(before[5])[0]*before[4]
    for _ in range(SPEC['fixed_point_iterations']):
        kappa,_,_ = trial(before,kappa,alpha,dt)
    target,after,aux = trial(before,kappa,alpha,dt)
    positive = np.maximum(kappa,target) > 0
    residual = np.zeros_like(kappa)
    residual[positive] = abs(kappa[positive]-target[positive])/np.maximum(kappa[positive],target[positive])
    assert np.max(residual) <= 1e-10 and np.min(kappa) >= 0 and np.min(after[4]) >= 0
    return after,aux,float(np.max(residual))


def diffuse(field,kappa):
    flux = kappa[:-1]*np.diff(field)/d[:-1]
    result = np.zeros(4)
    result[:-1] += flux/h[:-1]
    result[1:] -= flux/h[1:]
    return result


def rhs(time,y):
    report['continuous_rhs_calls'] += 1
    assert report['continuous_rhs_calls'] <= SPEC['budget']['maximum_continuous_rhs_calls']
    state = y[:20].reshape(5,4)
    n = buoyancy(state)
    a,gamma,loss = rates(n)
    kappa = a*state[4]
    shear = np.r_[kappa[:-1]*np.sum((np.diff(state[2:4],axis=1)/d[:-1])**2,axis=0),0.]
    work = np.r_[kappa[:-1]*n[:-1],0.]
    tendencies = np.stack([diffuse(x,kappa) for x in state[:4]]+[transport(kappa,1.)@state[4]+shear-loss*state[4]])
    return np.r_[tendencies.ravel(),shear,work,gamma*state[4]]


try:
    for item in SPEC['native_sources']:checked(item)
    boundary = json.loads(checked(SPEC['boundary_verification']).read_text())
    assert boundary['status'] == 'verified'
    reference = json.loads(checked(SPEC['native_reference']).read_text())
    with np.load(checked(reference['initial']),allow_pickle=False) as data:
        native = {n:data[n] for n in data.files}
    t = int(native['tau'])
    settings = reference['settings']
    original = np.stack([native[n][2,2,:,t] for n in ('temp','salt','u','v','tke','Nsqr')])
    h,d,z,zw = [native[n].astype(float) for n in ('dzt','dzw','zt','zw')]
    width = d.copy()
    width[-1] *= .5
    area = float(native['area_t'][2:4,2:4].sum())
    limit = np.minimum(-zw+d/2,native['ht'][2,2]+zw)
    constants = {}
    eos = checked(SPEC['eos'])
    for node in ast.parse(eos.read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            constants[node.targets[0].id] = eval(compile(ast.Expression(node.value),str(eos),'eval'),{},constants)
    empty = original.copy()
    i,j = SPEC['empty_interface'],SPEC['recipient_interface']
    empty[4,j] += empty[4,i]*width[i]/width[j]
    empty[4,i] = 0.
    assert np.isclose(width@empty[4],width@original[4],rtol=1e-15,atol=0)
    arrays = dict(original=original,empty=empty,h=h,d=d,z=z,limit=limit,width=width,area=np.asarray(area))
    definitions = [('original-no-transport',original,0.,SPEC['dt_seconds']),
                   ('empty-no-transport',empty,0.,SPEC['dt_seconds']),
                   ('empty-no-transport-half',empty,0.,SPEC['dt_seconds']/2),
                   ('empty-coupled',empty,1.,SPEC['dt_seconds']),
                   ('empty-coupled-half',empty,1.,SPEC['dt_seconds']/2)]
    zero = original.copy()
    zero[4] = 0
    definitions.append(('all-zero',zero,1.,SPEC['dt_seconds']))
    for label,before,alpha,dt in definitions:
        after,aux,residual = step(before,alpha,dt)
        arrays[label+'-before'],arrays[label+'-after'],arrays[label+'-aux'] = before,after,aux
        report['cases'].append(dict(label=label,alpha_tke=alpha,dt_seconds=dt,root_residual=residual))
    y0 = np.r_[empty[:5].ravel(),np.zeros(12)]
    continuous = solve_ivp(rhs,(0.,SPEC['dt_seconds']),y0,method='DOP853',rtol=2.5e-13,
                           atol=np.r_[np.full(16,1e-14),np.full(16,1e-20)],dense_output=True)
    assert continuous.success
    report['continuous_reference'] = dict(method='DOP853',rtol=2.5e-13,steps=len(continuous.t)-1,nfev=continuous.nfev)
    weights = settings['rho_0']*area*width
    errors = []
    for suffix,dt in [('',SPEC['dt_seconds']),('-half',SPEC['dt_seconds']/2)]:
        reference_y = continuous.sol(dt)
        arrays['continuous'+suffix] = reference_y
        scalar = arrays['empty-no-transport'+suffix+'-after']
        scalar_k = arrays['empty-no-transport'+suffix+'-aux'][0]
        late = scalar.copy()
        late[4] = expm(dt*transport(scalar_k,1.))@scalar[4]
        arrays['empty-late-transport'+suffix] = late
        coupled = arrays['empty-coupled'+suffix+'-after']
        errors.append(dict(dt_seconds=dt,coupled_bank_error_norm_J=float(np.linalg.norm((coupled[4]-reference_y[16:20])*weights)),late_bank_error_norm_J=float(np.linalg.norm((late[4]-reference_y[16:20])*weights))))
    assert report['column_steps'] == 6
    report.update(status='measured',producer=ref(__file__),specification=ref(SP),native_reference=SPEC['native_reference'],
        runtime=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,cpu_affinity=sorted(os.sched_getaffinity(0))),
        local_errors=errors,coupled_local_order=float(np.log2(errors[0]['coupled_bank_error_norm_J']/errors[1]['coupled_bank_error_norm_J'])),
        late_transport_local_order=float(np.log2(errors[0]['late_bank_error_norm_J']/errors[1]['late_bank_error_norm_J'])),
        bottom_coefficient_convention='All four W coefficients use A(Nmid)*mean energy, including the surface coefficient used by native TKE transport. Its no-transport physical/active-interface control matches V3; the unused old no-transport surface diagnostic retains its historical incoming convention.',
        decision='Coupled native-stencil transport column and delayed-transport control measured. Independent native dense equations, matrix/ODE moments, zero/import/budget/control parity and resolved local order are required before a native binding.')
    np.savez_compressed(ARCHIVE,**arrays)
    report['arrays'] = ref(ARCHIVE)
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds'] = time.perf_counter()-START
OUT.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report.get(k) for k in ('status','column_steps','matrix_moments','coupled_local_order','late_transport_local_order','seconds','error')}),flush=True)
