"""Native independent-column and conservative-transfer energy sensitivities."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from native_background_simulation_v1 import simulation
from native_midpoint_background_policy_v12 import install
from veros.core import utilities
from veros.checkpointing import CheckpointedIntegrator,BinomialSchedule
B=Path(__file__).resolve().parent
SP=B/'native-background-transport-products-v3-specification.json';SPEC=json.loads(SP.read_text())
OUT=B/'native-background-transport-products-v3-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter()
report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,control_AD_calls=0,observer_AD_calls=0,control_VJP_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),products=[],FD=[])


def ref(p):
    p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])

def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}

def save():
    report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')

def check(value,name,detail=None):
    report['checks'].append(dict(name=name,passed=bool(value),detail=detail));save();assert bool(value),name

def capture(label,carry):
    item,schema=snapshot(OUT/(label+'.npz'),carry);assert schema==report['carry_schema'];return item

def arrays(label,**values):
    p=OUT/(label+'.npz');assert not p.exists();np.savez_compressed(p,**{n:np.asarray(v) for n,v in values.items()});return ref(p)

def floating(carry):
    fields={n:v for n,v in carry.variables.items() if np.issubdtype(v.dtype,np.floating)}
    for name,values in carry.diagnostics.items():fields.update({'diagnostic_'+name+'_'+n:v for n,v in values.items() if np.issubdtype(v.dtype,np.floating)})
    return fields

def request(label,ad=False):
    report['stage']=label;report['native_evaluations']+=1;report['AD_calls']+=int(ad)
    assert report['native_evaluations']<=SPEC['budget']['native_evaluations'] and report['AD_calls']<=SPEC['budget']['AD_calls'];save()

report.update(producer=ref(__file__),specification=ref(SP));save()
try:
    checked(SPEC['producer'])
    admission=json.loads(checked(SPEC['spatial_verification']).read_text());check(admission['stage_composition_admitted'],'resolved circulation original physical prerequisite verified')
    spatial=json.loads(checked(admission['parent']).read_text());original=json.loads(checked(SPEC['homogeneous_report']).read_text())
    for name in ('policy','primitive','simulation_helper','carry_helper'):checked(SPEC[name])
    for item in SPEC['native_sources']:checked(item)
    source=checked(SPEC['carry_helper']);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'snapshot','restore'}]
    assert len(nodes)==2;exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
    report['policy']={n:v for n,v in install().items() if not callable(v)}
    model=simulation(dt_seconds=SPEC['dt_seconds']);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    report.update(settings=dict(model.state.settings.items()),carry_schema=spatial['carry_schema'],provenance=collect(dict(setup='native_background_transport_products_v3',device='cpu'),source_directory=OUT/'sources'))
    check(report['settings']==spatial['settings'],'same spatial native settings')
    for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==spatial['provenance'][name],'same runtime '+name)
    initial=restore(spatial['initial'],prepared.pack(model.state),report['carry_schema'])
    base=restore(SPEC['unperturbed_initial'],prepared.pack(model.state),report['carry_schema'])
    mode_u=initial.variables.u-base.variables.u;mode_w=initial.variables.w-base.variables.w
    def controlled(z):
        return prepared.replace_variables(initial,u=initial.variables.u+(z[0]-1)*mode_u,w=initial.variables.w+(z[0]-1)*mode_w)
    point=jnp.array([1.]);before=controlled(point)
    report['initial']=capture('spatial-product-initial',before)
    a,b=read(report['initial']),read(spatial['initial']);check(a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a),'exact admitted nonuniform initial state')
    endpoint=restore(spatial['endpoint'],prepared.pack(model.state),report['carry_schema']);report['baseline_endpoint']=spatial['endpoint']
    normal=read(original['normalization']);energy=jnp.asarray(normal['energy']);coefficient=jnp.asarray(normal['coefficient']);bank_ref=float(normal['background']);boundary_ref=normal['boundary']
    source=checked(SPEC['observer_helper']);node=next(n for n in ast.walk(ast.parse(source.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='features')
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),globals())
    report['normalization']=original['normalization'];report['baseline_features']=arrays('baseline-observer',features=features(endpoint))
    retained=json.loads(checked(SPEC['retained_products']).read_text())
    check(retained['status']=='measured' and len(retained['FD'])==4,'completed retained numerical batch')
    check(all(c['passed'] for c in retained['checks']),'retained producer gates')
    report['retained_native_evaluations']=retained['native_evaluations'];report['retained_AD_calls']=retained['AD_calls']
    for index,direction in enumerate(SPEC['directions']):
        _,tangent=jax.jvp(controlled,(point,),(jnp.asarray(direction),));report['control_AD_calls']+=1
        saved=read(retained['products'][index]['carry_tangent'])
        check(saved.keys()==floating(tangent).keys(),'same complete floating tangent schema')
        tangent=prepared.replace_variables(tangent,**{n:jnp.asarray(v) for n,v in saved.items() if n in tangent.variables})
        diagnostics={name:copy.copy(values) for name,values in tangent.diagnostics.items()}
        for name,values in diagnostics.items():
            with values.unlock():
                values.update({n:jnp.asarray(saved['diagnostic_'+name+'_'+n]) for n,v in values.items() if np.issubdtype(v.dtype,np.floating)})
        tangent=tangent._replace(diagnostics=diagnostics)
        check(all(np.array_equal(np.asarray(v),saved[n]) for n,v in floating(tangent).items()),'exact complete saved tangent transfer')
        report['observer_AD_calls']+=1;primal,product=jax.jvp(features,(endpoint,),(tangent,))
        check(np.isfinite(np.asarray(product)).all(),'finite corrected208observer tangent')
        report['products'].append(dict(direction=direction,initial_tangent=retained['products'][index]['initial_tangent'],carry_tangent=retained['products'][index]['carry_tangent'],features=arrays('corrected-observer-tangent-'+str(index),primal=primal,tangent=product)))
    seed=np.cos(np.arange(208)+.5);seed/=np.linalg.norm(seed)
    terminal=lambda c:jnp.vdot(jnp.asarray(seed),features(c))
    driver=CheckpointedIntegrator(prepared,terminal_objective=terminal,reverse_compiler_options=SPEC['reverse']['compiler_options'])
    request('spatial-complete-carry-VJP',ad=True)
    reverse=driver.value_and_grad(before,n_steps=1,schedule=BinomialSchedule(1,ram_checkpoints=1),checkpoint_device=jax.devices('cpu')[0])
    _,pullback=jax.vjp(controlled,point);gradient=np.asarray(pullback(reverse.gradient)[0]);report['control_VJP_calls']=1
    fields=floating(reverse.gradient);check(all(np.isfinite(np.asarray(v)).all() for v in fields.values()),'finite complete spatial input cotangent')
    replay=capture('spatial-checkpoint-endpoint',reverse.final);a,b=read(replay),read(spatial['endpoint'])
    check(a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a),'exact150field spatial checkpoint replay')
    report['reverse']=dict(endpoint=replay,carry_gradient=arrays('spatial-complete-carry-gradient',**fields),products=arrays('spatial-control-gradient',gradient=gradient,seed=seed,value=reverse.value),statistics=reverse.statistics)
    for item in report['products']:
        actual=np.dot(gradient,item['direction']);target=np.dot(read(item['features'])['tangent'],seed)
        check(np.isclose(actual,target,rtol=SPEC['criteria']['transpose_rtol'],atol=SPEC['criteria']['transpose_atol']),'full spatial transpose',dict(actual=float(actual),forward=float(target)))
    for index,direction in enumerate(SPEC['directions']):
        p=np.array(direction)
        for epsilon in SPEC['FD_scales']:
            pair={}
            for sign in (-1,1):
                z=np.array([1.])+sign*epsilon*p;name=f'FD-{index}-{epsilon}-{sign}'
                prior_row=next(row for row in retained['FD'] if row['direction']==index and row['epsilon']==epsilon and row['sign']==sign)
                final=restore(prior_row['endpoint'],prepared.pack(model.state),report['carry_schema'])
                pair[sign]=np.asarray(features(final));report['FD'].append(dict(direction=index,epsilon=epsilon,sign=sign,controls=z.tolist(),initial=prior_row['initial'],endpoint=prior_row['endpoint'],features=arrays(name+'-corrected-observer',features=pair[sign])))
            fd=(pair[1]-pair[-1])/(2*epsilon);target=read(report['products'][index]['features'])['tangent']
            errors=[float(np.linalg.norm(fd[lo:hi]-target[lo:hi])) for _,lo,hi in SPEC['feature_groups']]
            norms=[float(np.linalg.norm(target[lo:hi])) for _,lo,hi in SPEC['feature_groups']]
            passes=[e<=SPEC['criteria']['FD_absolute']+SPEC['criteria']['FD_relative']*n for e,n in zip(errors,norms)]
            check(all(passes),'original grouped spatial finite differences',dict(direction=index,epsilon=epsilon,errors=errors,passes=passes))
    check(report['native_evaluations']==1 and report['AD_calls']==1 and len(report['FD'])==4,'frozen spatial product/ordinary counts')
    report.update(status='measured',stage='complete',decision='Retained native full-carry forward and four ordinary rays, corrected mixing-stage208observers and new complete reverse captured. Independent five-pair physical/observer/finite-work audit required.',scope='One normalized circulation-strength control at1, same V12resolved tracer fixture, one original fine step. Complete initial U/Wmode histories controlled together. No long-horizon or source-model adoption.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_evaluations','AD_calls','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
