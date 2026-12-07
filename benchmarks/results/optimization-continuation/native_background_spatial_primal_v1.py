"""One native step with the existing unequal physical-bank contrast."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
os.environ['JAX_PLATFORMS']='cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from native_background_simulation_v1 import simulation
from native_midpoint_background_policy_v10 import install
from veros.core import utilities

B=Path(__file__).resolve().parent
SP=B/'native-background-spatial-primal-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-background-spatial-primal-v1-cpu';OUT.mkdir(exist_ok=False)
START=time.perf_counter()
report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.))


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
    checked(SPEC['producer'])
    admitted=json.loads(checked(SPEC['matched_time_verification']).read_text())
    check(admitted['matched_time_effect_admitted'],'homogeneous time prerequisite verified')
    original=json.loads(checked(SPEC['homogeneous_report']).read_text())
    for name in ('policy','primitive','simulation_helper','carry_helper'):checked(SPEC[name])
    for item in SPEC['native_sources']:checked(item)
    source=checked(SPEC['carry_helper']);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'snapshot','restore'}]
    assert len(nodes)==2;exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
    report['policy']={n:v for n,v in install().items() if not callable(v)}
    model=simulation(dt_seconds=SPEC['dt_seconds']);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    report.update(settings=dict(model.state.settings.items()),carry_schema=original['carry_schema'],provenance=collect(dict(setup='native_background_spatial_primal_v1',device='cpu'),source_directory=OUT/'sources'))
    check(report['settings']==original['prefix_settings'],'same fine-step physical settings')
    for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==original['provenance'][name],'same runtime '+name)
    homogeneous=restore(original['baseline']['initial'],prepared.pack(model.state),report['carry_schema'])
    tke=homogeneous.variables.tke.at[3,2:4,:,:].multiply(SPEC['column_energy_multiplier'])
    tke=utilities.enforce_boundaries(tke,True)
    initial=prepared.replace_variables(homogeneous,tke=tke)
    report['initial']=capture('spatial-initial',initial)
    a,control=read(report['initial']),read(original['baseline']['initial'])
    check(len(a)==150 and a.keys()==control.keys() and all(np.array_equal(a[n],control[n]) for n in a if n!='tke'),'only initial physical energy field changes')
    check(np.array_equal(a['tke'][2,2:4],control['tke'][2,2:4]) and np.array_equal(a['tke'][3,2:4],SPEC['column_energy_multiplier']*control['tke'][3,2:4]),'declared unequal column contrast and complete histories')
    check(np.array_equal(a['tke'][-2:],a['tke'][2:4]) and np.array_equal(a['tke'][:2],a['tke'][-4:-2]),'periodic physical energy halos')
    report.update(stage='single-spatial-native-step',native_evaluations=1);save()
    endpoint,_=prepared.step(initial)
    report['endpoint']=capture('spatial-endpoint',endpoint);prepared.check_status(endpoint)
    b=read(report['endpoint'])
    check(a.keys()==b.keys() and all(np.isfinite(b[n]).all() and a[n].dtype==b[n].dtype and a[n].shape==b[n].shape for n in a),'complete finite150field spatial pair')
    check(float(b['time']-a['time'])==SPEC['dt_seconds'] and int(b['itt'])==int(a['itt'])+1,'single physical step')
    t0,t1=int(a['tau']),int(b['tau'])
    check(np.all(b['tke'][2:4,2:4,:,t1]>=0) and np.all(b['research_background_energy']>=0),'strict nonnegative physical/background energy')
    check(np.all(b['salt'][2:4,2:4,:,t1]==35),'constant salinity preserved')
    reference=read(original['baseline']['states'][0])
    report['nonlocal_witness']={n:float(np.max(abs(b[n][2,2:4]-reference[n][2,2:4]))) for n in ('kappaM','K_diss_v')}
    report['stage_tendencies']={n:float(np.max(abs(b[n][2:4,2:4,:,t0]))*SPEC['dt_seconds']) for n in ('du','dv','dtemp','dsalt')}
    report['diagnosed_w_max']=float(np.max(abs(b['w'][2:4,2:4,:,t1])))
    report.update(status='measured',stage='complete',decision='Independent staggered global KE/source and column Wphysical/PE/tracer audits required before spatial product tests.',
        scope='One V10native step at unchanged physics, existing x-column3physicalTKE×5contrast. No derivatives, new supply law or longer integration.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_evaluations','nonlocal_witness','stage_tendencies','diagnosed_w_max','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
