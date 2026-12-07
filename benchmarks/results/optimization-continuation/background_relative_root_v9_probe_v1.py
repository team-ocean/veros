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
SP=B/'background-relative-root-v9-probe-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'background-relative-root-v9-probe-v1-cpu'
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
    report['settings']=parent['settings'];report['runtime']=parent['provenance']['runtime'];report['versions']=parent['provenance']['versions']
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
    original=json.loads(checked(SPEC['V6_measurements']).read_text());points=[]
    positive=read(next(x['arrays'] for x in original['cases'] if x['label']=='positive-control'));points.append(('positive-control',np.ones(3),positive['baseline'],None))
    case=next(x for x in original['cases'] if x['label']=='empty-interface-1');saved=read(case['arrays']);item=next(i for i,x in enumerate(case['FD']) if x['direction']==0 and x['epsilon']==.0003);points.append(('small-fund',saved['controls'][item],saved['FD_features'][item],1))
    case=next(x for x in original['cases'] if x['label']=='empty-interface-1');saved=read(case['arrays']);near=saved['baseline'].copy();near[68:84].reshape(4,4)[:,1]=1e-14
    points.append(('residual-fund',np.asarray([1.,1e-14,1.]),near,1))
    checks=[];rows=[]
    for label,point,previous,active in points:
        request(label);value=np.asarray(response(jnp.asarray(point)));fund=np.broadcast_to(np.r_[point,0.],(4,4));debit=value[52:68].reshape(4,4);remaining=value[68:84].reshape(4,4);old_remaining=previous[68:84].reshape(4,4)
        assert np.isfinite(value).all() and np.all(remaining>=0)
        if active is None:
            passed=bool(np.array_equal(value,previous));checks.append(passed);rows.append(dict(label=label,positive_control_exact=passed,maximum_feature_difference=float(np.max(abs(value-previous)))))
        else:
            relative=remaining[:,active]/fund[:,active];old_relative=old_remaining[:,active]/fund[:,active];passed=bool(np.all(relative<=500*np.finfo(float).eps));checks.append(passed);rows.append(dict(label=label,limiting_interface=active,V6_relative_slack=old_relative.tolist(),candidate_relative_slack=relative.tolist(),criterion=500*np.finfo(float).eps,original_criterion_passed=passed))
        path=OUT/(label+'.npz');np.savez_compressed(path,point=point,V6_features=previous,candidate_features=value)
    assert report['operator_evaluations']==3 and report['AD_calls']==0
    report.update(status='measured',stage='complete',mechanism_probe_passed=all(checks),cases=rows,decision='Test relativebankprecision fix and resolvedpositive control on frozenactualnative suboperator before coupled composition. No fullmodelstep or physicschange.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','mechanism_probe_passed','operator_evaluations','AD_calls','seconds','error','cases')}))
if report['status']!='measured':raise SystemExit(1)
