"""Full native V6 one-step products with physical and background work controls."""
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
from native_midpoint_background_policy_v9 import install
from veros.core.numerics import calc_initial_conditions_kernel
from veros.routines import tracing_context
from veros.checkpointing import CheckpointedIntegrator,BinomialSchedule

B=Path(__file__).resolve().parent
SP=B/'native-background-prefix-scale-diagnostic-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-prefix-scale-diagnostic-v1-cpu'
OUT.mkdir(exist_ok=False);START=time.perf_counter()
report=dict(status='running',stage='admission',evaluations=[],products=[],checks=[],native_evaluations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.))


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')


def check(value,name,detail=None):
    report['checks'].append(dict(name=name,passed=bool(value),detail=detail));save();assert bool(value),name


def arrays(label,**values):
    path=OUT/(label+'.npz');assert not path.exists()
    np.savez_compressed(path,**{n:np.asarray(v) for n,v in values.items()})
    assert sum(p.stat().st_size for p in OUT.glob('*.npz'))<=SPEC['budget']['maximum_saved_bytes']
    return ref(path)


def request(label,ad=False):
    report['stage']=label;report['native_evaluations']+=1;report['AD_calls']+=int(ad)
    assert report['native_evaluations']<=SPEC['budget']['native_evaluations'] and report['AD_calls']<=SPEC['budget']['AD_calls'];save()


def capture(label,carry):
    item,schema=snapshot(OUT/(label+'.npz'),carry);assert schema==report['carry_schema'];return item


report.update(producer=ref(__file__),specification=ref(SP),cases=[]);save()
try:
    checked(SPEC['producer'])
    probe=json.loads(checked(SPEC['precision_probe']).read_text());check(probe['status']=='measured' and probe['mechanism_probe_passed'],'relative precision mechanism admitted')
    for n in ('policy','primitive','simulation_helper','carry_helper'):checked(SPEC[n])
    for item in SPEC['native_sources']:checked(item)
    mixed=json.loads(checked(SPEC['mixed_suboperator_verification']).read_text());check(mixed['status']=='verified' and mixed['mixed_zero_right_products_admitted'],'verified unique-active suboperator products')
    proof=json.loads(checked(SPEC['primal_verification']).read_text());prior=json.loads(checked(proof['parent']).read_text());canonical=next(c for c in prior['cases'] if c['label']=='limited-heating')
    helper=checked(SPEC['carry_helper']);nodes=[n for n in ast.parse(helper.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'snapshot','restore'}];assert len(nodes)==2;exec(compile(ast.Module(body=nodes,type_ignores=[]),str(helper),'exec'),globals())
    report['policy']={n:v for n,v in install().items() if not callable(v)}
    model=simulation(dt_seconds=SPEC['dt_seconds']);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    initial=restore(canonical['initial'],prepared.pack(model.state),canonical['carry_schema'])
    report.update(settings=dict(model.state.settings.items()),carry_schema=canonical['carry_schema'],provenance=collect(dict(setup='native_background_prefix_scale_diagnostic_v1',device='cpu'),source_directory=OUT/'sources'))
    check(report['settings']==prior['settings'],'same native settings')
    for n in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][n]==prior['provenance'][n],'compatible runtime '+n)
    check(json.loads(checked(SPEC['two_prefix_verification']).read_text())['classification']=='initial_interval_timing_dominates_at_tested_tolerance','first-interval timing prerequisite')
    check(json.loads(checked(SPEC['previous_refinement_verification']).read_text())['status']=='verified','previous4prefix refinement verified')
    prefix_model=simulation(dt_seconds=SPEC['prefix_dt_seconds']);prefix_prepared=prefix_model.prepare_integrator(record_diagnostics=(),checkpoint=True);report['prefix_settings']=dict(prefix_model.state.settings.items());expected=dict(report['settings']);expected.update(dt_mom=SPEC['prefix_dt_seconds'],dt_tracer=SPEC['prefix_dt_seconds'],runlen=SPEC['prefix_dt_seconds']);check(report['prefix_settings']==expected,'only declared initial timestep differs');report['trajectories']=[]
    candidate_proof=json.loads(checked(SPEC['candidate_forward_verification']).read_text());check(candidate_proof['candidate_forward_products_admitted'] and not candidate_proof['candidate_positive_Taylor_gate_passed'],'failed original Taylor gate retained');definitions=[(f'funding-{epsilon}-{sign}',np.array([1.,1.,1.+epsilon*sign])) for epsilon in SPEC['diagnostic_scales'] for sign in (-1,1)]
    for label,point in definitions:
        current=restore(canonical['initial'],prefix_prepared.pack(prefix_model.state),canonical['carry_schema']);funds=SPEC['background_reference']*jnp.broadcast_to(jnp.r_[jnp.asarray(point),0.],current.variables.research_background_energy.shape)*current.variables.maskW;current=prefix_prepared.replace_variables(current,research_background_energy=funds);row=dict(label=label,point=point.tolist(),initial=capture(label+'-initial',current),states=[]);report['trajectories'].append(row)
        for step in range(16):
            request(label+'-prefix-'+str(step+1));current,_=prefix_prepared.step(current);prefix_prepared.check_status(current);row['states'].append(capture(label+'-prefix-'+str(step+1),current));save()
        check(float(current.variables.time)==14.0625 and int(current.variables.itt)==16,'matched first interval');before=read(row['states'][-1]);current=restore(row['states'][-1],prepared.pack(model.state),report['carry_schema']);roundtrip=capture(label+'-transition',current);after=read(roundtrip);check(before.keys()==after.keys() and all(np.array_equal(before[n],after[n]) for n in before),'complete150field carry preserved at timestep transition');row['transition']=roundtrip
        for step in range(21):
            request(label+'-remainder-'+str(step+1));current,_=prepared.step(current);prepared.check_status(current);row['states'].append(capture(label+'-remainder-'+str(step+1),current));save()
        check(float(current.variables.time)==309.375 and int(current.variables.itt)==37,'matched final time and clocks')
    assert report['native_evaluations']==148 and report['AD_calls']==0
    report.update(status='measured',stage='complete',decision='Four same-branch diagnostic funding trajectories captured at0.05and0.1radii. Independently audit all148physical pairs and compare central slopes with original AD and analytic saved-tangent contraction. These amplitudes do not replace original0.001/0.0003Taylor failure. No scheme or finite-point admission.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_evaluations','AD_calls','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
