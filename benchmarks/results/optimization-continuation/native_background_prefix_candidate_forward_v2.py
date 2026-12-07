"""Full37step two-timestep candidate funding products and cumulative allocations."""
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
SP=B/'native-background-prefix-candidate-forward-v2-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-prefix-candidate-forward-v2-cpu'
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
    report.update(settings=dict(model.state.settings.items()),carry_schema=canonical['carry_schema'],provenance=collect(dict(setup='native_background_prefix_candidate_forward_v2',device='cpu'),source_directory=OUT/'sources'))
    check(report['settings']==prior['settings'],'same native settings')
    for n in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][n]==prior['provenance'][n],'compatible runtime '+n)
    normalization=read(SPEC['physical_normalization']);energy=jnp.asarray(normalization['energy']);coefficient=jnp.asarray(normalization['coefficient']);bank_ref=SPEC['background_reference']
    boundary_ref=np.abs(read(canonical['endpoint'])['research_boundary_pe_flux'][2:4,2:4]);assert np.min(boundary_ref)>0
    report['normalization']=arrays('fixed-reference-normalization',energy=energy,coefficient=coefficient,background=bank_ref,boundary=boundary_ref)
    check(json.loads(checked(SPEC['candidate_selection']).read_text())['selected_candidate']['admitted_for_derivative_validation'],'fixed prefix candidate selected');check(json.loads(checked(SPEC['constant_salt_verification']).read_text())['constant_salt_arithmetic_mechanism_admitted'],'V10salt arithmetic mechanism verified');salt_probe=json.loads(checked(SPEC['salt_probe']).read_text());retained=json.loads(checked(SPEC['candidate_report']).read_text());prefix_model=simulation(dt_seconds=SPEC['prefix_dt_seconds']);prefix_prepared=prefix_model.prepare_integrator(record_diagnostics=(),checkpoint=True);report['prefix_settings']=dict(prefix_model.state.settings.items());expected=dict(report['settings']);expected.update(dt_mom=SPEC['prefix_dt_seconds'],dt_tracer=SPEC['prefix_dt_seconds'],runlen=SPEC['prefix_dt_seconds']);check(report['prefix_settings']==expected,'only frozen prefix timestep differs')
    def integrator(step):return prefix_prepared if step<16 else prepared
    def step_dt(step):return SPEC['prefix_dt_seconds'] if step<16 else SPEC['dt_seconds']
    def controlled(z):
        vs=initial.variables;funds=bank_ref*jnp.broadcast_to(jnp.r_[z,0.],vs.research_background_energy.shape)*vs.maskW
        return prepared.replace_variables(initial,research_background_energy=funds)
    def features(endpoint,dt_seconds=SPEC['dt_seconds']):
        vs = endpoint.variables
        r = (slice(2, 4), slice(2, 4))
        sl = (*r, slice(None), vs.tau)
        nmid = 0.5 * (vs.Nsqr[2:4, 2:4, :, vs.taum1] + vs.Nsqr[2:4, 2:4, :, vs.tau])
        gamma = model.state.settings.c_eps * jnp.sqrt(nmid / 2)
        mean = vs.tke_diss[r] / gamma
        k = vs.kappaM[r]
        width = vs.dzw.at[-1].multiply(0.5)
        flux = model.state.settings.alpha_tke * 0.5 * (k[..., 1:] + k[..., :-1]) * (mean[..., 1:] - mean[..., :-1]) / vs.dzt[1:]
        imported = jnp.zeros_like(mean).at[..., :-1].add(flux / width[:-1]).at[..., 1:].add(-flux / width[1:])
        dt = dt_seconds
        return jnp.concatenate((vs.temp[sl].ravel(), (vs.salt[sl] - 35).ravel(), (vs.tke[sl] / 1e-06).ravel(), (vs.kappaH[r][..., :-1] / coefficient[..., :-1]).ravel(), vs.u[sl].ravel(), vs.v[sl].ravel(), (dt * vs.K_diss_v[r] / energy).ravel(), (dt * vs.P_diss_v[r] / energy).ravel(), (dt * vs.tke_diss[r] / energy).ravel(), (dt * imported / energy).ravel(), (vs.research_background_energy[r] / bank_ref).ravel(), (vs.research_background_kappa[r][..., :-1] / 2e-05).ravel(), (dt * vs.research_background_work[r] / bank_ref).ravel(), vs.research_background_factor[r].ravel(), (vs.research_boundary_pe_flux[r] / jnp.asarray(boundary_ref)).ravel()))
    check(json.loads(checked(SPEC['mechanism_verification']).read_text())['stepwise_full_carry_propagation_admitted'],'ordinary-state tangent mechanism admitted')
    point=jnp.ones(3);report['control_AD_calls']=0;report['observer_AD_calls']=0;report['ordinary_steps']=0;report['trajectory_length']=37
    def floating(carry):
        values={n:v for n,v in carry.variables.items() if np.issubdtype(v.dtype,np.floating)}
        for name,fields in carry.diagnostics.items():values.update({'diagnostic_'+name+'_'+n:v for n,v in fields.items() if np.issubdtype(v.dtype,np.floating)})
        return values
    baseline=dict(initial=capture('baseline-initial',controlled(point)),states=[],step_features=[]);report['baseline']=baseline;current=controlled(point)
    for step,expected_item in enumerate(SPEC['retained_states']):
        request('baseline-step-'+str(step+1));current,_=integrator(step).step(current);report['ordinary_steps']+=1;prepared.check_status(current);check(np.all(np.asarray(current.variables.salt[2:4,2:4,:,current.variables.tau])==35),'exact constant salinity throughout candidate');item=capture('baseline-step-'+str(step+1),current);expected,actual=read(expected_item),read(item);check(expected.keys()==actual.keys() and all(np.allclose(expected[n],actual[n],rtol=SPEC['physical_criteria']['native_equation_rtol'],atol=SPEC['physical_criteria']['native_equation_atol']) if np.issubdtype(actual[n].dtype,np.floating) else np.array_equal(expected[n],actual[n]) for n in expected),'V9reference original equation-tolerance parity');
        if step<3:
            known=read(salt_probe['trajectories'][0]['states'][step]);check(actual.keys()==known.keys() and all(np.array_equal(actual[n],known[n]) for n in actual),'exactV10mechanism baseline replay')
        baseline['states'].append(item);baseline['step_features'].append(arrays('baseline-step-features-'+str(step+1),features=features(current,step_dt(step))))
    baseline['features']=arrays('baseline-final-features',features=features(current));report['streamed_products']=[]
    for index,p in enumerate(np.eye(3)):
        report['control_AD_calls']+=1;current,tangent=jax.jvp(controlled,(point,),(jnp.asarray(p),));product=dict(direction=p.tolist(),initial_tangent=arrays('direction-'+str(index)+'-initial-tangent',**floating(tangent)),steps=[]);report['streamed_products'].append(product)
        for step in range(37):
            before=current;request('JVP-direction-'+str(index)+'-step-'+str(step+1),ad=True);candidate,tangent=jax.jvp(lambda c:integrator(step).step(c)[0],(before,),(tangent,));request('ordinary-direction-'+str(index)+'-step-'+str(step+1));current,_=integrator(step).step(before);report['ordinary_steps']+=1;prepared.check_status(current);check(np.all(np.asarray(current.variables.salt[2:4,2:4,:,current.variables.tau])==35),'exact constant salinity throughout candidate');prepared.check_status(candidate)
            values=floating(current);candidate_fields=floating(candidate);check(all(np.allclose(np.asarray(values[n]),np.asarray(candidate_fields[n]),rtol=SPEC['physical_criteria']['native_equation_rtol'],atol=SPEC['physical_criteria']['native_equation_atol']) for n in values),'AD candidate original numerical parity');check(np.all(np.asarray(candidate.variables.research_background_energy)>=0) and np.all(np.asarray(candidate.variables.tke[2:4,2:4,:,candidate.variables.tau])>=0),'AD candidate strict nonnegative reservoirs')
            expected=read(baseline['states'][step]);current_fields={n:np.asarray(v) for n,v in current.variables.items()}
            for name,fields in current.diagnostics.items():current_fields.update({'diagnostic_'+name+'_'+n:np.asarray(v) for n,v in fields.items()})
            for n in report['carry_schema']['carry_flags']:current_fields['carry_'+n]=np.asarray(getattr(current,n))
            check(current_fields.keys()==expected.keys() and all(np.array_equal(current_fields[n],expected[n]) for n in expected),'ordinary propagated full150field baseline replay')
            tangent_fields=floating(tangent);check(np.all(np.asarray(tangent.variables.salt[2:4,2:4,:,current.variables.tau])==0),'exact zero salt funding tangent throughout');check(all(np.isfinite(np.asarray(x)).all() for x in tangent_fields.values()),'complete finite carried tangent')
            report['observer_AD_calls']+=1;primal,observed_tangent=jax.jvp(lambda c:features(c,step_dt(step)),(current,),(tangent,));check(np.isfinite(np.asarray(observed_tangent)).all(),'finite208feature tangent');product['steps'].append(dict(tangent=arrays('direction-'+str(index)+'-carry-tangent-'+str(step+1),**tangent_fields),features=arrays('direction-'+str(index)+'-features-'+str(step+1),primal=primal,tangent=observed_tangent)));save()
    report['FD_trajectories']=[]
    for index,p in enumerate(np.eye(3)):
        for epsilon in SPEC['FD_scales']:
            pair={}
            for sign in (-1,1):
                z=np.ones(3)+sign*epsilon*p;name=f'FD-{index}-{epsilon}-{sign}'
                if False:
                    reused=retained['trajectories'][1];row=dict(direction=index,epsilon=epsilon,sign=sign,controls=z.tolist(),initial=reused['initial'],states=reused['states'],reused=True);current=restore(reused['states'][-1],prepared.pack(model.state),report['carry_schema'])
                else:
                    current=controlled(jnp.asarray(z));row=dict(direction=index,epsilon=epsilon,sign=sign,controls=z.tolist(),initial=capture(name+'-initial',current),states=[],reused=False)
                    for step in range(37):
                        request(name+'-step-'+str(step+1));current,_=integrator(step).step(current);report['ordinary_steps']+=1;prepared.check_status(current);check(np.all(np.asarray(current.variables.salt[2:4,2:4,:,current.variables.tau])==35),'exact constant salinity throughout candidate');row['states'].append(capture(name+'-step-'+str(step+1),current))
                report['FD_trajectories'].append(row);value=np.asarray(features(current));check(np.isfinite(value).all(),'finite ordinary final208features');row['features']=arrays(name+'-final-features',features=value);pair[sign]=value;save()
            fd=(pair[1]-pair[-1])/(2*epsilon);expected=read(report['streamed_products'][index]['steps'][-1]['features'])['tangent'];errors=[float(np.linalg.norm(fd[lo:hi]-expected[lo:hi])) for _,lo,hi in SPEC['feature_groups']];norms=[float(np.linalg.norm(expected[lo:hi])) for _,lo,hi in SPEC['feature_groups']];report.setdefault('FD',[]).append(dict(direction=index,epsilon=epsilon,errors=errors,norms=norms,groups_pass=[e<=SPEC['criteria']['FD_absolute']+SPEC['criteria']['FD_relative']*n for e,n in zip(errors,norms)]));save()
    assert report['native_evaluations']==703 and report['AD_calls']==111 and report['ordinary_steps']==592 and report['control_AD_calls']==3 and report['observer_AD_calls']==111
    report.update(status='measured',stage='complete',decision='Complete37step V10salt-arithmetic candidate products and all original-scale trajectories captured. V9reference parity and exactV10mechanism replay checked; no V9finite-point trajectory reused. Independent physical/final-feature/cumulative-allocation/Taylor gates required before segmented checkpoint or admission.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_evaluations','AD_calls','ordinary_steps','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
