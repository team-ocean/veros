"""One funding tangent along the uniformly halved two-phase native baseline."""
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

B=Path(__file__).resolve().parent
SP=B/'native-background-matched-time-forward-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-background-matched-time-forward-v1-cpu';OUT.mkdir(exist_ok=False)
START=time.perf_counter()
report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,control_AD_calls=0,
    ordinary_steps=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),baseline=dict(states=[]),product=dict(steps=[]))


def ref(p):
    p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')


def check(value,name,detail=None):
    report['checks'].append(dict(name=name,passed=bool(value),detail=detail));save();assert bool(value),name


def request(label,ad=False):
    report['stage']=label;report['native_evaluations']+=1;report['AD_calls']+=int(ad)
    assert report['native_evaluations']<=SPEC['budget']['native_evaluations'] and report['AD_calls']<=SPEC['budget']['AD_calls'];save()


def capture(label,carry):
    item,schema=snapshot(OUT/(label+'.npz'),carry);assert schema==report['carry_schema'];return item


def floating(carry):
    values={n:v for n,v in carry.variables.items() if np.issubdtype(v.dtype,np.floating)}
    for name,fields in carry.diagnostics.items():values.update({'diagnostic_'+name+'_'+n:v for n,v in fields.items() if np.issubdtype(v.dtype,np.floating)})
    return values


def arrays(label,**values):
    p=OUT/(label+'.npz');assert not p.exists();np.savez_compressed(p,**{n:np.asarray(v) for n,v in values.items()})
    assert sum(p.stat().st_size for p in OUT.glob('*.npz'))<=SPEC['budget']['maximum_saved_bytes'];return ref(p)


report.update(producer=ref(__file__),specification=ref(SP));save()
try:
    checked(SPEC['producer'])
    admission=json.loads(checked(SPEC['candidate_admission']).read_text())
    check(admission['cumulative_native_checkpoint_candidate_admitted'],'selected cumulative native response admitted')
    original=json.loads(checked(SPEC['coarse_report']).read_text())
    for n in ('policy','primitive','simulation_helper','carry_helper'):checked(SPEC[n])
    for item in SPEC['native_sources']:checked(item)
    source=checked(SPEC['carry_helper']);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'snapshot','restore'}]
    assert len(nodes)==2;exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
    report['policy']={n:v for n,v in install().items() if not callable(v)}
    model=simulation(dt_seconds=SPEC['dt_seconds']);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    prefix_model=simulation(dt_seconds=SPEC['prefix_dt_seconds']);prefix=prefix_model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    report.update(settings=dict(model.state.settings.items()),prefix_settings=dict(prefix_model.state.settings.items()),
        carry_schema=original['carry_schema'],provenance=collect(dict(setup='native_background_matched_time_forward_v1',device='cpu'),source_directory=OUT/'sources'))
    expected=dict(original['settings']);expected.update(dt_mom=SPEC['dt_seconds'],dt_tracer=SPEC['dt_seconds'],runlen=SPEC['dt_seconds'])
    check(report['settings']==expected,'only coarse timestep/runlen halved')
    expected=dict(original['prefix_settings']);expected.update(dt_mom=SPEC['prefix_dt_seconds'],dt_tracer=SPEC['prefix_dt_seconds'],runlen=SPEC['prefix_dt_seconds'])
    check(report['prefix_settings']==expected,'only prefix timestep/runlen halved')
    for name in ('runtime','versions','native_extensions','cpu_affinity'):
        check(report['provenance'][name]==original['provenance'][name],'same native runtime '+name)
    initial=restore(original['baseline']['initial'],prepared.pack(model.state),report['carry_schema'])
    def controlled(z):
        funds=SPEC['background_reference']*jnp.broadcast_to(jnp.r_[z,0.],initial.variables.research_background_energy.shape)*initial.variables.maskW
        return prepared.replace_variables(initial,research_background_energy=funds)
    point=jnp.ones(3)
    current,tangent=jax.jvp(controlled,(point,),(jnp.array([0.,0.,1.]),));report['control_AD_calls']=1
    report['baseline']['initial']=capture('baseline-initial',current)
    a,b=read(report['baseline']['initial']),read(original['baseline']['initial'])
    check(len(a)==150 and a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a),'identical150field scientific initial state')
    report['useful_initial']=capture('useful-point-initial',controlled(point+jnp.array([0.,0.,SPEC['epsilon']])))
    report['product'].update(direction=[0.,0.,1.],initial_tangent=arrays('initial-funding-tangent',**floating(tangent)))
    for step in range(SPEC['n_steps']):
        integrator=prefix if step<SPEC['prefix_steps'] else prepared
        before=current;request('JVP-step-'+str(step+1),ad=True)
        candidate,tangent=jax.jvp(lambda carry:integrator.step(carry)[0],(before,),(tangent,))
        request('ordinary-step-'+str(step+1));current,_=integrator.step(before);report['ordinary_steps']+=1
        integrator.check_status(candidate);integrator.check_status(current)
        values=floating(current);candidate_values=floating(candidate)
        check(values.keys()==candidate_values.keys() and all(np.allclose(np.asarray(values[n]),np.asarray(candidate_values[n]),rtol=SPEC['physical_criteria']['native_equation_rtol'],atol=SPEC['physical_criteria']['native_equation_atol']) for n in values),'ordinary/AD candidate original equation tolerance')
        check(np.all(np.asarray(current.variables.salt[2:4,2:4,:,current.variables.tau])==35) and np.all(np.asarray(tangent.variables.salt[2:4,2:4,:,current.variables.tau])==0),'constant salt and zero funding tangent')
        check(np.min(np.asarray(current.variables.research_background_energy))>=0 and np.min(np.asarray(candidate.variables.research_background_energy))>=0,'strict nonnegative background reservoirs')
        check(np.min(np.asarray(current.variables.tke[2:4,2:4,:,current.variables.tau]))>=0 and np.min(np.asarray(candidate.variables.tke[2:4,2:4,:,candidate.variables.tau]))>=0,'strict nonnegative physical energy')
        fields=floating(tangent);check(fields.keys()==values.keys() and all(np.isfinite(np.asarray(v)).all() for v in fields.values()),'complete finite native carried tangent')
        report['baseline']['states'].append(capture('baseline-step-'+str(step+1),current))
        report['product']['steps'].append(dict(tangent=arrays('funding-carry-tangent-'+str(step+1),**fields)))
        save()
    check(report['native_evaluations']==148 and report['AD_calls']==74 and report['ordinary_steps']==74,'frozen model/product counts')
    check(float(current.variables.time)==309.375 and int(current.variables.itt)==74,'same physical horizon')
    report.update(status='measured',stage='complete',decision='Uniformly halved native baseline and fullcarry funding tangent captured. Independent physical audit and compensated useful point required before judging time effect.',
        scope='Same V10linearEOS scientific initial state,32fine+42coarse steps. Ordinary states propagated independently of local AD candidate primals; no ordinary finite-difference rerun, new control radius or reverse test.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_evaluations','AD_calls','ordinary_steps','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
