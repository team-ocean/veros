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
from native_midpoint_background_policy_v10 import install
from veros.core.numerics import calc_initial_conditions_kernel
from veros.routines import tracing_context
from veros.checkpointing import CheckpointedIntegrator,BinomialSchedule

B=Path(__file__).resolve().parent
SP=B/'native-background-constant-salt-probe-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-constant-salt-probe-v1-cpu'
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
    report.update(settings=dict(model.state.settings.items()),carry_schema=canonical['carry_schema'],provenance=collect(dict(setup='native_background_constant_salt_probe_v1',device='cpu'),source_directory=OUT/'sources'))
    expected=dict(prior['settings']);expected.update(dt_mom=SPEC['dt_seconds'],dt_tracer=SPEC['dt_seconds'],runlen=SPEC['dt_seconds']);check(report['settings']==expected,'only declared prefix timestep differs')
    for n in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][n]==prior['provenance'][n],'compatible runtime '+n)
    check(json.loads(checked(SPEC['candidate_verification']).read_text())['candidate_positive_Taylor_gate_passed']==False,'original Taylor failure retained');report['trajectories']=[]
    def controlled(z):
        funds=SPEC['background_reference']*jnp.broadcast_to(jnp.r_[z,0.],initial.variables.research_background_energy.shape)*initial.variables.maskW
        return prepared.replace_variables(initial,research_background_energy=funds)
    definitions=[('baseline',np.ones(3))]+[(f'funding-{e}-{sign}',np.array([1.,1.,1.+sign*e])) for e in SPEC['FD_scales'] for sign in (-1,1)]
    for label,point in definitions:
        current=controlled(jnp.asarray(point));row=dict(label=label,point=point.tolist(),initial=capture(label+'-initial',current),states=[]);report['trajectories'].append(row)
        for step in range(3):
            request(label+'-step-'+str(step+1));current,_=prepared.step(current);prepared.check_status(current);check(np.all(np.asarray(current.variables.salt[2:4,2:4,:,current.variables.tau])==35),'exact constant salinity');row['states'].append(capture(label+'-step-'+str(step+1),current));save()
    current,tangent=jax.jvp(controlled,(jnp.ones(3),),(jnp.array([0.,0.,1.]),));report['control_AD_calls']=1;report['tangent_steps']=[]
    def floating(c):
        values={n:v for n,v in c.variables.items() if np.issubdtype(v.dtype,np.floating)}
        for name,fields in c.diagnostics.items():values.update({'diagnostic_'+name+'_'+n:v for n,v in fields.items() if np.issubdtype(v.dtype,np.floating)})
        return values
    report['initial_tangent']=arrays('initial-tangent',**floating(tangent))
    for step in range(3):
        before=current;request('JVP-step-'+str(step+1),ad=True);candidate,tangent=jax.jvp(lambda c:prepared.step(c)[0],(before,),(tangent,));request('ordinary-JVP-step-'+str(step+1));current,_=prepared.step(before);prepared.check_status(current);fields=floating(tangent);check(all(np.isfinite(np.asarray(x)).all() for x in fields.values()),'complete finite tangent');check(np.all(np.asarray(tangent.variables.salt[2:4,2:4,:,current.variables.tau])==0),'exact zero constant-salt funding tangent');report['tangent_steps'].append(dict(state=capture('JVP-state-'+str(step+1),current),tangent=arrays('JVP-tangent-'+str(step+1),**fields)))
    from veros.core import utilities
    from veros.core.operators import numpy as npx,at,update
    namespace=dict(npx=npx,at=at,update=update,utilities=utilities);nodes=[n for n in ast.walk(ast.parse(checked(SPEC['policy']).read_text())) if isinstance(n,ast.FunctionDef) and n.name in ('cn','cn_salt')];check(len(nodes)==2,'frozen actual tracer operators extracted');exec(compile(ast.Module(body=nodes,type_ignores=[]),'frozen-tracer-operators','exec'),namespace)
    mask=model.state.variables.maskT;profile=jnp.broadcast_to(jnp.array([35.,35.01,35.02,35.03]),mask.shape)*mask;kappa=current.variables.kappaH;surface=jnp.zeros_like(model.state.variables.forc_salt_surface);actual=namespace['cn_salt'](model.state,profile,kappa,mask,surface);_,shift=jax.jvp(lambda x:namespace['cn_salt'](model.state,x,kappa,mask,surface),(profile,),(mask,));report['operator_calls']=1;report['operator_AD_calls']=1;report['nonconstant_profile']=arrays('nonconstant-profile',old=profile,actual=actual,shift_tangent=shift,kappa=kappa,mask=mask,dzt=model.state.variables.dzt,dzw=model.state.variables.dzw,area_t=model.state.variables.area_t)
    assert report['native_evaluations']==21 and report['AD_calls']==3
    report.update(status='measured',stage='complete',decision='Three-step V10salt-arithmetic mechanism probe captured on original funding rays, complete tangents and a nonconstant-profile/constant-shift test. Independent physical equations/source-isolation/conditioning comparison required. Original full37step Taylor failure remains retained.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_evaluations','AD_calls','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
