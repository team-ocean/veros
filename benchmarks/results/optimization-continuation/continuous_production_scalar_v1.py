"""Verify the constant-production primitive with an independent linear system."""
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

os.environ['JAX_PLATFORMS']='cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm,expm_frechet
from continuous_production_rule_v1 import linear_production

ROOT=Path(__file__).resolve().parent
SP=ROOT/'continuous-production-scalar-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=ROOT/'continuous-production-scalar-v1.json'
assert not OUT.exists();START=time.perf_counter()
result=dict(status='running',checks=[],cases=[],new_native_steps=0,native_AD_calls=0,scalar_AD_transforms=0)

def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])

def check(value,name):
    result['checks'].append(dict(name=name,passed=bool(value)));assert bool(value),name

def oracle(x):
    E,P,rate,dt=x
    a=np.array([[-rate*dt,0,P*dt],[1,0,0],[0,0,0.]])
    v=np.array([E,0,1.]);flow=expm(a);value=(flow@v)[:2]
    derivative=np.empty((2,4));derivative[:,0]=flow[:2,0]
    for i,da in ((1,np.array([[0,0,dt],[0,0,0],[0,0,0.]])),
                 (2,np.array([[-dt,0,0],[0,0,0],[0,0,0.]])),
                 (3,np.array([[-rate,0,P],[0,0,0],[0,0,0.]]))):
        derivative[:,i]=(expm_frechet(a,da,compute_expm=False)@v)[:2]
    return value,derivative

try:
    checked(SPEC['rule'])
    study=json.loads(checked(SPEC['saved_primal']).read_text());case=study['cases'][1]
    with np.load(checked(case['initial'])) as a,np.load(checked(case['endpoint'])) as b,np.load(checked(case['credited_source'])) as p:
        tau=int(a['tau']);E=a['tke'][2,2,:,tau].copy();P=p['rate'][2,2].copy();dt=float(case['settings']['dt_tracer'])
        N=b['Nsqr'][2,2,:,int(b['tau'])].copy();nu=b['kappaM'][2,2]/b['Prandtlnumber'][2,2]
        rate=case['settings']['c_eps']*b['sqrttke'][2,2]/b['mxl'][2,2];rate[:-1]+=nu[:-1]*N[:-1]/E[:-1]
    cases=list(SPEC['explicit_cases'])+[dict(label=f'saved-interface-{i}',x=[float(E[i]),float(P[i]),float(rate[i]),dt]) for i in range(4)]
    fn=jax.jit(lambda x:jnp.stack(linear_production(*x)))
    derivative=jax.jit(jax.jacfwd(fn));seed=jnp.array([.6,-.8])
    for row in cases:
        x=np.array(row['x']);value=np.asarray(fn(jnp.asarray(x)));jac=np.asarray(derivative(jnp.asarray(x)))
        primal,pullback=jax.vjp(fn,jnp.asarray(x));gradient=np.asarray(pullback(seed)[0]);result['scalar_AD_transforms']+=2
        target,target_jac=oracle(x)
        check(np.allclose(value,target,rtol=1e-12,atol=1e-14),'matrix exponential primal '+row['label'])
        check(np.allclose(jac,target_jac,rtol=1e-9,atol=1e-11),'Frechet derivative '+row['label'])
        check(np.isfinite(jac).all() and np.allclose(gradient,np.asarray(seed)@jac,rtol=1e-5,atol=1e-9),'complete scalar transpose '+row['label'])
        E0,P0,rate0,dt0=x;residual=E0+dt0*P0-value[0]-dt0*rate0*value[1]
        scale=max(E0+dt0*P0,1e-300)
        check(abs(residual)/scale<=500*np.finfo(float).eps and np.min(value)>=0,'energy identity and positivity '+row['label'])
        result['cases'].append(dict(label=row['label'],inputs=x.tolist(),value=value.tolist(),matrix_reference=target.tolist(),maximum_jacobian_error=float(np.max(abs(jac-target_jac))),energy_relative_residual=float(abs(residual)/scale)))
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),
                  decision='Exact constant-production energy endpoint/mean and scalar derivatives pass independent matrix-exponential/Frechet checks. Next test a column with the same mean factor on active viscosity and diffusivity; no native or temporal-adequacy promotion follows.')
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({n:result.get(n) for n in ('status','seconds','error')}))
