"""Two successive native joint-transport intervals through finite funding limitation."""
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
from native_midpoint_background_policy_v14 import install
B=Path(__file__).resolve().parent
SP=B/'native-joint-transport-continuation-v1-specification.json';SPEC=json.loads(SP.read_text())
OUT=B/'native-joint-transport-continuation-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter()
report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),cases=[],operator_evaluations=0)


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

report.update(producer=ref(__file__),specification=ref(SP));save()
try:
    checked(SPEC['producer']);verification=json.loads(checked(SPEC['verification']).read_text());check(verification['two_point_native_joint_transport_admitted'],'verified native joint transport prerequisite')
    prior=json.loads(checked(SPEC['parent']).read_text());check(prior['status']=='measured','measured native parent')
    for name in ('policy','primitive','simulation_helper','carry_helper'):checked(SPEC[name])
    for item in SPEC['native_sources']:checked(item)
    source=checked(SPEC['carry_helper']);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'snapshot','restore'}]
    assert len(nodes)==2;exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
    policy=install();report['policy']={n:v for n,v in policy.items() if not callable(v)}
    model=simulation(dt_seconds=SPEC['dt_seconds']);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    report.update(settings=dict(model.state.settings.items()),carry_schema=prior['carry_schema'],provenance=collect(dict(setup='native_joint_transport_continuation_v1',device='cpu'),source_directory=OUT/'sources'))
    check(report['settings']==prior['settings'],'unchanged native configuration with declared replacement transport law')
    for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==prior['provenance'][name],'same runtime '+name)
    current=restore(prior['cases'][0]['endpoint'],prepared.pack(model.state),report['carry_schema'])
    previous=prior['cases'][0]['endpoint'];report['starting_endpoint']=previous
    for step in range(2):
        label='interval-'+str(step+2);initial=capture(label+'-initial',current)
        a,old=read(initial),read(previous);check(a.keys()==old.keys() and len(a)==150 and all(np.array_equal(a[n],old[n]) for n in a),'exact complete preceding endpoint resumed')
        prepared.install(current,model.state)
        operator=np.asarray(policy['transport_generator'](model.state));report['operator_evaluations']+=1
        path=OUT/(label+'-upwind-generator.npz');np.savez_compressed(path,generator=operator)
        check(operator.shape==(16,16) and np.isfinite(operator).all(),'finite native upwind operator diagnostic')
        report.update(stage='native-'+label,native_evaluations=report['native_evaluations']+1);save()
        final,_=prepared.step(current);prepared.check_status(final);endpoint=capture(label+'-endpoint',final);b=read(endpoint)
        check(a.keys()==b.keys() and all(np.isfinite(b[n]).all() and a[n].shape==b[n].shape and a[n].dtype==b[n].dtype for n in a),'complete finite native carry')
        r=(slice(2,4),slice(2,4));t0,t1=int(a['tau']),int(b['tau']);dt=SPEC['dt_seconds'];settings=report['settings']
        check(float(b['time']-a['time'])==dt and int(b['itt'])==int(a['itt'])+1,'one native interval')
        check(np.all(b['tke'][r][:,:,:,t1]>=0) and np.all(b['research_background_energy']>=0),'strict nonnegative physical/background energy')
        pre_t=b['temp'][r][:,:,:,t1]-dt*b['dtemp_vmix'][r];pre_s=b['salt'][r][:,:,:,t1]-dt*b['dsalt_vmix'][r]
        n=settings['grav']*(1.67e-4*np.diff(pre_t,axis=-1)-.78e-3*np.diff(pre_s,axis=-1))/a['dzw'][:-1];n=np.concatenate((n,n[...,-1:]),axis=-1);mid=.5*(n+b['Nsqr'][r][:,:,:,t1]);gamma=settings['c_eps']*np.sqrt(mid/2);mean=b['tke_diss'][r]/gamma;target=settings['c_k']*np.sqrt(2/mid)*mean
        root=float(np.max(abs(b['kappaM'][r]-target)/np.maximum(b['kappaM'][r],target)));check(root<=SPEC['physical_criteria']['root_absolute'],'original native joint root')
        report['cases'].append(dict(label=label,initial=initial,endpoint=endpoint,transport_generator=ref(path),quick_root_residual=root));save()
        current=final;previous=endpoint
    check(report['native_evaluations']==2 and report['AD_calls']==0 and report['operator_evaluations']==2,'frozen two successive native counts')
    report.update(status='measured',stage='complete',decision='Two successive native joint-transport intervals captured. Independent funded-CN, joint moments, feasibility/complementarity and original physical budgets required before multi-step derivatives.',scope='V14research joint native-upwind spatial generator and exact energy moments; successive baseline intervals2and3to2.63671875s, same original scientific criteria. Native explicit-advection switches stay off for the replaced kernel; effective transport law is declared in policy metadata. No production/default or derivative support claim.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_evaluations','operator_evaluations','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
