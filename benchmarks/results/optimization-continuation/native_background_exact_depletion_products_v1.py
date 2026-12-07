"""Two-step native funding sensitivities across background-bank depletion."""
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
SP=B/'native-background-exact-depletion-products-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-exact-depletion-products-v1-cpu'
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
    report.update(settings=dict(model.state.settings.items()),carry_schema=canonical['carry_schema'],provenance=collect(dict(setup='native_background_exact_depletion_products_v1',device='cpu'),source_directory=OUT/'sources'))
    check(report['settings']==prior['settings'],'same native settings')
    for n in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][n]==prior['provenance'][n],'compatible runtime '+n)
    check(json.loads(checked(SPEC['tail_verification']).read_text())['all_saved_physics_admitted'],'exact depletion physical prerequisite');initial=restore(SPEC['initial_state'],prepared.pack(model.state),canonical['carry_schema'])
    normalization=read(SPEC['physical_normalization']);energy=jnp.asarray(normalization['energy']);coefficient=jnp.asarray(normalization['coefficient']);bank_ref=SPEC['background_reference']
    boundary_ref=np.abs(read(canonical['endpoint'])['research_boundary_pe_flux'][2:4,2:4]);assert np.min(boundary_ref)>0
    report['normalization']=arrays('fixed-reference-normalization',energy=energy,coefficient=coefficient,background=bank_ref,boundary=boundary_ref)
    def controlled(z):
        vs=initial.variables;funds=vs.research_background_energy+bank_ref*jnp.broadcast_to(jnp.r_[z,0.],vs.research_background_energy.shape)*vs.maskW
        return prepared.replace_variables(initial,research_background_energy=funds)
    def features(endpoint):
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
        dt = SPEC['dt_seconds']
        return jnp.concatenate((vs.temp[sl].ravel(), (vs.salt[sl] - 35).ravel(), (vs.tke[sl] / 1e-06).ravel(), (vs.kappaH[r][..., :-1] / coefficient[..., :-1]).ravel(), vs.u[sl].ravel(), vs.v[sl].ravel(), (dt * vs.K_diss_v[r] / energy).ravel(), (dt * vs.P_diss_v[r] / energy).ravel(), (dt * vs.tke_diss[r] / energy).ravel(), (dt * imported / energy).ravel(), (vs.research_background_energy[r] / bank_ref).ravel(), (vs.research_background_kappa[r][..., :-1] / 2e-05).ravel(), (dt * vs.research_background_work[r] / bank_ref).ravel(), vs.research_background_factor[r].ravel(), (vs.research_boundary_pe_flux[r] / jnp.asarray(boundary_ref)).ravel()))
    def trajectory(start):
        middle,_=prepared.step(start);endpoint,_=prepared.step(middle);return middle,endpoint
    def response(z):
        _,endpoint=trajectory(controlled(z));return features(endpoint)
    seed=np.cos(np.arange(208)+.5);seed/=np.linalg.norm(seed)
    terminal=lambda carry:jnp.vdot(jnp.asarray(seed),features(carry))
    driver=CheckpointedIntegrator(prepared,terminal_objective=terminal,reverse_compiler_options={'xla_backend_optimization_level':0})
    accepted=json.loads(checked(SPEC['one_step_report']).read_text());accepted_row=next(c for c in accepted['cases'] if c['label']=='positive-control');second=json.loads(checked(SPEC['second_step_report']).read_text());check(json.loads(checked(SPEC['second_step_verification']).read_text())['second_step_physics_admitted'],'second-step physical preflight')
    for definition in SPEC['cases']:
        label=definition['label'];point=jnp.asarray(definition['point']);dirs=np.asarray(definition['directions']);request(label+'-baseline');before=controlled(point);middle,after=trajectory(before);prepared.check_status(middle);prepared.check_status(after);baseline=np.asarray(features(after));row=dict(label=label,point=definition['point'],zero_interface=definition['zero_interface'],central=definition['central'],initial=capture(label+'-initial',before),endpoint=capture(label+'-endpoint',after),middle=capture(label+'-middle',middle),baseline_features=arrays(label+'-baseline',values=baseline),products=[],evaluations=[]);report['cases'].append(row)
        check(baseline.shape==(208,) and np.isfinite(baseline).all(),'finite208feature baseline '+label)
        if definition['zero_interface'] is None:
            for expected_item,item in ((SPEC['initial_state'],row['initial']),(SPEC['retained_middle'],row['middle']),(SPEC['retained_endpoint'],row['endpoint'])):
                expected,actual=read(expected_item),read(item);check(expected.keys()==actual.keys() and len(actual)==150 and all(np.array_equal(expected[k],actual[k]) for k in expected),'exact150field retained two-step replay')
        tangents=[]
        for index,p in enumerate(dirs):
            request(label+'-JVP-'+str(index),ad=True);primal,tangent=jax.jvp(response,(point,),(jnp.asarray(p),));primal,tangent=np.asarray(primal),np.asarray(tangent);check(np.allclose(primal,baseline,rtol=1e-10,atol=1e-9) and np.isfinite(tangent).all(),'native full JVP replay '+label+' '+str(index));tangents.append(tangent);row['products'].append(dict(kind='JVP',direction=p.tolist(),arrays=arrays(label+'-JVP-'+str(index),primal=primal,tangent=tangent)))
        request(label+'-checkpoint-VJP',ad=True);reverse=driver.value_and_grad(before,n_steps=2,schedule=BinomialSchedule(2,ram_checkpoints=1),checkpoint_device=jax.devices('cpu')[0]);_,pullback=jax.vjp(controlled,point);gradient=np.asarray(pullback(reverse.gradient)[0]);target=np.stack(tangents)@seed;contraction=dirs@gradient;fields={n:v for n,v in reverse.gradient.variables.items() if np.issubdtype(v.dtype,np.floating)}
        for name,values in reverse.gradient.diagnostics.items():fields.update({'diagnostic_'+name+'_'+n:v for n,v in values.items() if np.issubdtype(v.dtype,np.floating)})
        row['products'].append(dict(kind='VJP',arrays=arrays(label+'-VJP',seed=seed,gradient=gradient,directions=dirs,tangents=np.stack(tangents)),carry_gradient=arrays(label+'-complete-carry-gradient',**fields),endpoint=capture(label+'-reverse-endpoint',reverse.final),statistics=reverse.statistics))
        check(all(np.isfinite(np.asarray(x)).all() for x in fields.values()) and np.allclose(contraction,target,rtol=SPEC['criteria']['transpose_rtol'],atol=SPEC['criteria']['transpose_atol']),'complete checkpoint transpose '+label,dict(actual=contraction.tolist(),forward=target.tolist()))
        for index,p in enumerate(dirs):
            for epsilon in SPEC['FD_scales']:
                pair={}
                for sign in ([-1,1] if definition['central'] else [1]):
                    z=np.asarray(definition['point'])+epsilon*sign*p;assert np.all(z>=0);name=f'{label}-FD-{index}-{epsilon}-{sign}';request(name);before=controlled(jnp.asarray(z));middle,after=trajectory(before);prepared.check_status(middle);prepared.check_status(after);value=np.asarray(features(after));check(np.isfinite(value).all(),'finite ordinary '+name);pair[sign]=value;row['evaluations'].append(dict(direction=index,epsilon=epsilon,sign=sign,arrays=arrays(name,controls=z,features=value),initial=capture(name+'-initial',before),endpoint=capture(name+'-endpoint',after),middle=capture(name+'-middle',middle)))
                fd=(pair[1]-pair[-1])/(2*epsilon) if definition['central'] else (pair[1]-baseline)/epsilon;expected=tangents[index];errors=[float(np.linalg.norm(fd[lo:hi]-expected[lo:hi])) for _,lo,hi in SPEC['feature_groups']];norms=[float(np.linalg.norm(expected[lo:hi])) for _,lo,hi in SPEC['feature_groups']];row.setdefault('FD',[]).append(dict(direction=index,epsilon=epsilon,errors=errors,norms=norms,groups_pass=[e<=SPEC['criteria']['FD_absolute']+SPEC['criteria']['FD_relative']*n for e,n in zip(errors,norms)]));save()
    assert report['native_evaluations']==SPEC['budget']['native_evaluations'] and report['AD_calls']==SPEC['budget']['AD_calls']
    report.update(status='measured',stage='complete',decision='Two-step native funding products, checkpoint and26ordinary physical pairs captured. Independent physical and full208final-step observer gates decide admission. No longer-window or global extension.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_evaluations','AD_calls','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
