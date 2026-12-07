"""One-step native midpoint products for energy, stratification and shear."""
import ast
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.environ['JAX_PLATFORMS']='cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from native_finite_energy_policy_v1 import simulation
from native_midpoint_production_policy_v2 import install
from veros.core.numerics import calc_initial_conditions_kernel
from veros.routines import tracing_context

B=Path(__file__).resolve().parent
SP=B/'native-midpoint-ad-preflight-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-midpoint-ad-preflight-v1-cpu'
OUT.mkdir(exist_ok=False);START=time.perf_counter()
report=dict(status='running',stage='admission',evaluations=[],products=[],checks=[],native_evaluations=0,
            AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.))


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')


def check(value,name,detail=None):
    report['checks'].append(dict(name=name,passed=bool(value),detail=detail));save()
    assert bool(value),name


def arrays(label,**values):
    path=OUT/(label+'.npz');assert not path.exists()
    np.savez_compressed(path,**{n:np.asarray(v) for n,v in values.items()})
    assert sum(p.stat().st_size for p in OUT.glob('*.npz'))<=SPEC['budget']['maximum_saved_bytes']
    return ref(path)


def request(label,ad=False):
    report['stage']=label;report['native_evaluations']+=1;report['AD_calls']+=int(ad)
    assert report['native_evaluations']<=17 and report['AD_calls']<=4
    save()


def capture(label,carry):
    item,schema=snapshot(OUT/(label+'.npz'),carry)
    assert schema==report['carry_schema']
    return item


report.update(producer=ref(__file__),specification=ref(SP));save()
try:
    checked(SPEC['producer']);checked(SPEC['policy']);checked(SPEC['primitive']);checked(SPEC['simulation_helper'])
    proof=json.loads(checked(SPEC['hour_verification']).read_text())
    check(proof['status']=='verified' and proof['temporal_gates']['passed'] and proof['source_transfer_gates']['passed'],'verified native-hour accuracy')
    prior=json.loads(checked(SPEC['native_reference']).read_text())
    canonical=next(r for r in prior['cases'] if r['label']=='predicted_shear')
    for item in SPEC['native_sources']:checked(item)
    helper=checked(SPEC['carry_helper'])
    nodes=[n for n in ast.parse(helper.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='snapshot']
    assert len(nodes)==1
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(helper),'exec'),globals())
    policy=install();check(policy['helper']==SPEC['policy'] and policy['primitive']==SPEC['primitive'],'exact frozen midpoint policy')
    report['policy']={n:v for n,v in policy.items() if not callable(v)}
    model=simulation(dt_seconds=SPEC['dt_seconds'],energy_multiplier=SPEC['energy_multiplier'],shear_amplitude=SPEC['shear_amplitude'],prandtl=1.)
    prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);initial=prepared.pack(model.state)
    report['settings']=dict(model.state.settings.items());report['carry_schema']=canonical['carry_schema']
    report['provenance']=collect(dict(setup='native_midpoint_ad_preflight_v1',device='cpu'),source_directory=OUT/'sources')
    for name in ('runtime','versions','native_extensions','cpu_affinity'):
        check(report['provenance'][name]==canonical['provenance'][name],'compatible native runtime '+name)

    def controlled(z):
        vs=initial.variables
        mean=jnp.sum(vs.temp*vs.dzt[None,None,:,None],axis=2,keepdims=True)/jnp.sum(vs.dzt)
        carry=prepared.replace_variables(initial,tke=vs.tke*jnp.exp(z[0]),
            temp=vs.temp+jnp.expm1(z[1])*(vs.temp-mean)*vs.maskT[...,None],u=vs.u*jnp.exp(z[2]))
        state=prepared._make_state(carry.variables)
        with tracing_context(),state.variables.unlock():
            state.variables.update(calc_initial_conditions_kernel(state))
        return carry._replace(variables=state.variables)

    def features(endpoint):
        vs=endpoint.variables;sl=(slice(2,-2),slice(2,-2),slice(None),vs.tau)
        nominal=model.state.settings.c_k*vs.mxl*vs.sqrttke/vs.Prandtlnumber
        factor=vs.kappaH[2:-2,2:-2,:-1]/nominal[2:-2,2:-2,:-1]
        return jnp.concatenate((vs.temp[sl].ravel(),(vs.salt[sl]-35).ravel(),(vs.tke[sl]/1e-6).ravel(),
                                factor.ravel(),vs.u[sl].ravel(),vs.v[sl].ravel()))

    def response(z):
        endpoint,_=prepared.step(controlled(z))
        return features(endpoint)

    point=jnp.zeros(3);request('baseline')
    start=controlled(point);endpoint,_=prepared.step(start);prepared.check_status(endpoint)
    baseline=np.asarray(features(endpoint));report['baseline_input']=capture('baseline-input',start)
    report['baseline_endpoint']=capture('baseline-endpoint',endpoint);report['baseline_features']=arrays('baseline-features',values=baseline)
    for key,item in (('initial',report['baseline_input']),('endpoint',report['baseline_endpoint'])):
        a,b=read(canonical[key]),read(item)
        check(a.keys()==b.keys() and len(a)==145 and all(np.array_equal(a[n],b[n]) for n in a),'full canonical replay '+key)
    check(len(baseline)==92 and np.isfinite(baseline).all() and np.min(baseline[32:48])>0 and np.min(baseline[48:60])>0,'finite physical baseline')
    columns=[]
    for index in range(3):
        request('JVP-'+str(index),ad=True)
        primal,tangent=jax.jvp(response,(point,),(jnp.eye(3)[index],))
        primal,tangent=np.asarray(primal),np.asarray(tangent);columns.append(tangent)
        report['products'].append(dict(kind='JVP',index=index,arrays=arrays('JVP-'+str(index),primal=primal,tangent=tangent)))
        check(np.allclose(primal,baseline,rtol=1e-10,atol=1e-9) and np.isfinite(tangent).all(),'native JVP replay '+str(index))
    jac=np.stack(columns,axis=1);seed=np.cos(np.arange(len(baseline))+.5);seed/=np.linalg.norm(seed)
    request('VJP',ad=True);primal,pullback=jax.vjp(response,point)
    gradient=np.asarray(pullback(jnp.asarray(seed))[0]);target=seed@jac
    report['products'].append(dict(kind='VJP',arrays=arrays('VJP',primal=primal,seed=seed,gradient=gradient,jacobian=jac)))
    check(np.allclose(primal,baseline,rtol=1e-10,atol=1e-9) and np.isfinite(gradient).all()
          and np.allclose(gradient,target,rtol=1e-5,atol=1e-9),'complete native transpose',dict(gradient=gradient.tolist(),forward=target.tolist()))
    for index in range(3):
        for epsilon in (1e-3,3e-4):
            pair=[]
            for sign in (1,-1):
                label=f'FD-{index}-{epsilon}-{sign}';request(label)
                z=np.eye(3)[index]*epsilon*sign;before=controlled(jnp.asarray(z))
                after,_=prepared.step(before);prepared.check_status(after);values=np.asarray(features(after));pair.append(values)
                report['evaluations'].append(dict(label=label,index=index,epsilon=epsilon,sign=sign,arrays=arrays(label,controls=z,features=values),
                    initial=capture(label+'-input',before),endpoint=capture(label+'-endpoint',after)))
                check(np.isfinite(values).all() and np.min(values[32:48])>0 and np.min(values[48:60])>0,'finite physical endpoint '+label)
            fd=(pair[0]-pair[1])/(2*epsilon)
            groups=[(0,16),(16,32),(32,48),(48,60),(60,76),(76,92)]
            errors=[float(np.linalg.norm(fd[a:b]-jac[a:b,index])) for a,b in groups]
            norms=[float(np.linalg.norm(jac[a:b,index])) for a,b in groups]
            check(all(e<=1e-8+.002*n for e,n in zip(errors,norms)),f'original group differences {index} {epsilon}',dict(errors=errors,norms=norms))
    report.update(status='measured',stage='complete',decision='Native midpoint one-step products and original-scale FD groups pass for three controls and92features. Independent saved physical/product reconstruction is required before full-hour checkpoint sensitivity admission; no broader physics or adoption follows.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_evaluations','AD_calls','seconds','error')}),flush=True)
