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
SP=B/'background-mixed-zero-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'background-mixed-zero-v1-cpu'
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
    module=__import__(policy_path.stem)
    module.install()
    kernel=friction.implicit_vert_friction.function
    kernel=getattr(kernel,'__wrapped__',kernel)
    background=inspect.getclosurevars(kernel).nonlocals['background']
    cn=inspect.getclosurevars(background).nonlocals['cn']
    report['settings']=parent['settings'];report['historical_runtime']=parent['provenance']['runtime'];report['versions']=parent['provenance']['versions']
    import platform,sys,jaxlib
    report['execution_runtime']=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),jax=jax.__version__,jaxlib=jaxlib.__version__,numpy=np.__version__,devices=[str(x) for x in jax.devices()])
    assert report['execution_runtime']==SPEC['execution_runtime']
    case=next(c for c in parent['cases'] if c['label']=='limited-heating')
    a,b=read(case['initial']),read(case['endpoint']);tau=int(a['tau']);region=(slice(2,4),slice(2,4));sl=(*region,slice(None))
    base=SimpleNamespace(**{n:jnp.asarray(v) for n,v in a.items()});base.tau=tau
    settings=SimpleNamespace(**parent['settings']);turbulent=jnp.asarray(b['kappaM']);bank_reference=1e-8;n_reference=base.Nsqr[sl+(tau,)]
    def response(z):
        vs=copy.copy(base);vs.research_background_energy=bank_reference*jnp.broadcast_to(jnp.r_[z,0.],base.research_background_energy.shape)*base.maskW
        state=SimpleNamespace(variables=vs,settings=settings)
        with tracing_context():
            total,extra,nnew,factor=background(state,turbulent)
            temp=cn(state,vs.temp[...,tau],total,vs.maskT,vs.forc_temp_surface);salt=cn(state,vs.salt[...,tau],total,vs.maskT,vs.forc_salt_surface)
        debit=settings.dt_mom*extra*.5*(vs.Nsqr[...,tau]+nnew)
        return jnp.concatenate((factor[region].ravel(),temp[sl].ravel(),(salt[sl]-35).ravel(),(nnew[sl]/n_reference).ravel(),(debit[sl]/bank_reference).ravel(),((vs.research_background_energy-debit)[sl]/bank_reference).ravel()))
    response=jax.jit(response)
    seed=np.sin(np.arange(84)+.5)/np.sqrt(84)
    report.update(initial=case['initial'],endpoint=case['endpoint'],bank_reference=bank_reference,feature_groups=SPEC['feature_groups'])
    for definition in SPEC['cases']:
        label=definition['label'];point=jnp.asarray(definition['point']);directions=np.asarray(definition['directions'])
        request(label+'-baseline');baseline=np.asarray(response(point));assert baseline.shape==(84,) and np.isfinite(baseline).all()
        derivatives=[]
        for index,p in enumerate(directions):
            request(label+'-JVP-'+str(index),ad=True);primal,tangent=jax.jvp(response,(point,),(jnp.asarray(p),));assert np.array_equal(np.asarray(primal),baseline) and np.isfinite(tangent).all();derivatives.append(np.asarray(tangent))
        request(label+'-VJP',ad=True);value,pullback=jax.vjp(response,point);reverse=np.asarray(pullback(jnp.asarray(seed))[0]);assert np.array_equal(np.asarray(value),baseline) and np.isfinite(reverse).all()
        controls=[];values=[];fd_metadata=[]
        for index,p in enumerate(directions):
            for epsilon in SPEC['FD_scales']:
                for sign in ([-1,1] if definition['central'] else [1]):
                    z=np.asarray(definition['point'])+sign*epsilon*p;assert np.all(z>=0)
                    request(f'{label}-FD-{index}-{sign}-{epsilon}');value=np.asarray(response(jnp.asarray(z)));assert np.isfinite(value).all();controls.append(z);values.append(value);fd_metadata.append(dict(direction=index,epsilon=epsilon,sign=sign))
        path=OUT/(label+'.npz');np.savez_compressed(path,point=np.asarray(point),baseline=baseline,directions=directions,JVP=np.asarray(derivatives),seed=seed,VJP=reverse,controls=np.asarray(controls),FD_features=np.asarray(values))
        report['cases'].append(dict(label=label,zero_interface=definition['zero_interface'],central=definition['central'],arrays=ref(path),FD=fd_metadata,factor=baseline[:4].tolist()))
        save()
    assert report['AD_calls']==SPEC['budget']['AD_calls'] and report['operator_evaluations']==SPEC['budget']['operator_evaluations']
    report.update(status='measured',stage='complete',decision='Three mixed-zero nativeV6background suboperator points and a positivecontrol measured. Independent dense CN and unique-active right-derivative/transpose oracle must decide admission. Not fullcoupled timestep, Frechetgradient outsidefeasibledomain, physicalbankrecharge or globaladoption.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','operator_evaluations','AD_calls','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
