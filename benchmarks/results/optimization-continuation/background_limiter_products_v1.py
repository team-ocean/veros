"""Saved native-column background-limiter products, without ocean integration."""
import copy
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time
import traceback

os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
os.environ['JAX_PLATFORMS']='cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from veros.core import friction
from veros.routines import tracing_context

B=Path(__file__).resolve().parent
SP=B/'background-limiter-products-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'background-limiter-products-v1-cpu'
OUT.mkdir(exist_ok=False);START=time.perf_counter()
report=dict(status='running',stage='admission',cases=[],operator_evaluations=0,AD_calls=0,new_model_steps=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')


def request(stage,ad=False):
    report['stage']=stage;report['AD_calls']+=int(ad);report['operator_evaluations']+=1
    assert report['AD_calls']<=SPEC['budget']['AD_calls'] and report['operator_evaluations']<=SPEC['budget']['operator_evaluations']
    save()


report.update(producer=ref(__file__),specification=ref(SP));save()
try:
    checked(SPEC['producer']);policy_path=checked(SPEC['policy'])
    prerequisite=json.loads(checked(SPEC['prerequisite']).read_text());assert prerequisite['status']=='verified' and prerequisite['concurrent_bank_primal_admitted']
    parent=json.loads(checked(prerequisite['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text())
    for item in primary['native_sources']:checked(item)
    module_spec=importlib.util.spec_from_file_location('limiter_policy',policy_path);module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    module.install()
    kernel=friction.implicit_vert_friction.function
    kernel=getattr(kernel,'__wrapped__',kernel)
    background=inspect.getclosurevars(kernel).nonlocals['background']
    cn=inspect.getclosurevars(background).nonlocals['cn']
    report['settings']=parent['settings'];report['runtime']=parent['provenance']['runtime'];report['versions']=parent['provenance']['versions']
    for case in parent['cases']:
        a,b=read(case['initial']),read(case['endpoint']);tau=int(a['tau']);region=(slice(2,4),slice(2,4));sl=(*region,slice(None))
        base=SimpleNamespace(**{n:jnp.asarray(v) for n,v in a.items()});base.tau=tau
        settings=SimpleNamespace(**parent['settings']);turbulent=jnp.asarray(b['kappaM'])
        bank_reference=case['background_specific_energy'];n_reference=base.Nsqr[sl+(tau,)]
        variables=('factor','temperature','salinity','stratification','background_debit','background_remaining')
        def response(z):
            vs=copy.copy(base)
            vs.research_background_energy=base.research_background_energy*jnp.exp(z[0])
            vs.forc_temp_surface=base.forc_temp_surface*jnp.exp(z[2])
            state=SimpleNamespace(variables=vs,settings=settings)
            with tracing_context():
                total,extra,nnew,factor=background(state,turbulent*jnp.exp(z[1]))
                temp=cn(state,vs.temp[...,tau],total,vs.maskT,vs.forc_temp_surface)
                salt=cn(state,vs.salt[...,tau],total,vs.maskT,vs.forc_salt_surface)
            debit=settings.dt_mom*extra*.5*(vs.Nsqr[...,tau]+nnew)
            return jnp.concatenate((factor[region].ravel(),temp[sl].ravel(),(salt[sl]-35).ravel(),
                (nnew[sl]/n_reference).ravel(),(debit[sl]/bank_reference).ravel(),
                ((vs.research_background_energy-debit)[sl]/bank_reference).ravel()))
        response=jax.jit(response);point=jnp.zeros(3)
        request(case['label']+'-baseline');baseline=np.asarray(response(point));assert baseline.shape==(84,) and np.isfinite(baseline).all()
        columns=[]
        for index in range(3):
            request(case['label']+'-JVP-'+str(index),ad=True)
            primal,tangent=jax.jvp(response,(point,),(jnp.eye(3)[index],))
            assert np.allclose(primal,baseline,rtol=1e-12,atol=1e-11) and np.isfinite(tangent).all();columns.append(np.asarray(tangent))
        jac=np.stack(columns,axis=1);seed=np.cos(np.arange(84)+.5);seed/=np.linalg.norm(seed)
        request(case['label']+'-VJP',ad=True);primal,pullback=jax.vjp(response,point);gradient=np.asarray(pullback(jnp.asarray(seed))[0])
        assert np.isfinite(gradient).all() and np.allclose(primal,baseline,rtol=1e-12,atol=1e-11)
        controls=[];values=[]
        for index in range(3):
            for epsilon in SPEC['FD_scales']:
                for sign in (1,-1):
                    request(case['label']+f'-FD-{index}-{epsilon}-{sign}')
                    z=np.eye(3)[index]*epsilon*sign;value=np.asarray(response(jnp.asarray(z)));assert np.isfinite(value).all()
                    controls.append(z);values.append(value)
        path=OUT/(case['label']+'.npz');np.savez_compressed(path,baseline=baseline,jacobian=jac,seed=seed,gradient=gradient,controls=np.array(controls),FD_features=np.array(values))
        report['cases'].append(dict(label=case['label'],initial=case['initial'],endpoint=case['endpoint'],arrays=ref(path),feature_groups=list(variables),factor_log_bank_derivative=jac[:4,0].tolist()))
        save()
    assert report['AD_calls']==16 and report['operator_evaluations']==68
    report.update(status='measured',stage='complete',decision='Operator products measured; independent implicit CN and original-scale FD gates determine whether the derivative is admitted. No full-native derivative claim.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','operator_evaluations','AD_calls','seconds','error')}))
