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
from native_midpoint_background_policy_v14 import install
from veros.core import utilities
from coupled_advected_wbank_moments_v1 import transport_generator
from veros.checkpointing import CheckpointedIntegrator,BinomialSchedule
B=Path(__file__).resolve().parent
SP=B/'native-joint-transport-matched-time-v1-specification.json';SPEC=json.loads(SP.read_text())
OUT=B/'native-joint-transport-matched-time-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter()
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
    admission=json.loads(checked(SPEC['spatial_verification']).read_text());check(admission['two_point_native_joint_transport_admitted'],'joint transport native physical prerequisite verified')
    spatial=json.loads(checked(admission['parent']).read_text());spatial=dict(spatial,initial=spatial['cases'][0]['initial']);original=json.loads(checked(SPEC['homogeneous_report']).read_text())
    for name in ('policy','primitive','simulation_helper','carry_helper'):checked(SPEC[name])
    for item in SPEC['native_sources']:checked(item)
    source=checked(SPEC['carry_helper']);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'snapshot','restore'}]
    assert len(nodes)==2;exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
    report['policy']={n:v for n,v in install().items() if not callable(v)}
    model=simulation(dt_seconds=SPEC['dt_seconds']);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    report.update(settings=dict(model.state.settings.items()),carry_schema=spatial['carry_schema'],provenance=collect(dict(setup='native_joint_transport_matched_time_v1',device='cpu'),source_directory=OUT/'sources'))
    expected=dict(spatial['settings']);expected.update(dt_mom=SPEC['dt_seconds'],dt_tracer=SPEC['dt_seconds'],runlen=SPEC['dt_seconds']);check(report['settings']==expected,'only uniform half timestep differs')
    for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==spatial['provenance'][name],'same runtime '+name)
    initial=restore(spatial['initial'],prepared.pack(model.state),report['carry_schema'])
    base=restore(SPEC['unperturbed_initial'],prepared.pack(model.state),report['carry_schema'])
    mode_u=initial.variables.u-base.variables.u;mode_w=initial.variables.w-base.variables.w
    def controlled(z):
        return prepared.replace_variables(initial,u=initial.variables.u+(z[0]-1)*mode_u,w=initial.variables.w+(z[0]-1)*mode_w)
    point=jnp.array([1.]);before=controlled(point)
    report['initial']=capture('spatial-product-initial',before)
    a,b=read(report['initial']),read(spatial['initial']);check(a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a),'exact admitted nonuniform initial state')
    normal=read(original['normalization']);energy=jnp.asarray(normal['energy']);coefficient=jnp.asarray(normal['coefficient']);bank_ref=float(normal['background']);boundary_ref=normal['boundary']
    source=checked(SPEC['observer_helper']);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)]
    check({n.name for n in nodes}=={'operator_for','features'},'joint transport observation helpers')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
    report['normalization']=original['normalization']
    def work(c):
        vs=c.variables;r=(slice(2,4),slice(2,4));width=vs.dzw.at[-1].multiply(.5)
        return model.state.settings.rho_0*SPEC['dt_seconds']*jnp.sum((vs.P_diss_v[r]-vs.research_background_work[r])*vs.area_t[r][...,None]*width)
    def validate(c):
        prepared.check_status(c);vs=c.variables
        check(np.all(np.asarray(vs.research_background_energy)>=0) and np.all(np.asarray(vs.tke[2:4,2:4,:,vs.tau])>=0),'strict nonnegative physical/background carry')
    verification=json.loads(checked(SPEC['coarse_verification']).read_text());check(verification['three_step_circulation_admitted'],'coarse three-step response independently verified')
    report['trajectories']=[]
    for label,z in [('baseline',jnp.array([1.])),('useful',jnp.array([1.001]))]:
        current=controlled(z);row=dict(label=label,controls=np.asarray(z).tolist(),initial=capture(label+'-initial',current),states=[],operators=[],step_features=[],step_work_J=[]);report['trajectories'].append(row)
        for step in range(6):
            row['operators'].append(arrays(label+'-operator-'+str(step+1),generator=operator_for(current)))
            request(label+'-'+str(step+1));current,_=prepared.step(current);validate(current)
            row['states'].append(capture(label+'-endpoint-'+str(step+1),current));row['step_features'].append(arrays(label+'-observer-'+str(step+1),features=features(current)));row['step_work_J'].append(float(work(current)))
        row['cumulative_work_J']=sum(row['step_work_J'])
    check(report['native_evaluations']==12 and report['AD_calls']==0,'frozen half-step call counts')
    report.update(status='measured',stage='complete',decision='Uniform half-step baseline/useful trajectories captured at the same2.63671875s horizon. Independent physical and original1percent response-contamination screen required.',scope='V14six half timesteps; same initial circulation, energy, forcing, geometry, original+.001circulation change. No new ADor longer horizon.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_evaluations','AD_calls','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
