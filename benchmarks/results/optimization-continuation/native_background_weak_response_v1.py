"""One separately declared larger perturbation diagnoses the weak background response."""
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
from native_midpoint_background_policy_v6 import install
from native_wbank_spectral_audit_v1 import spectral_reference
from scipy.optimize import brentq
from veros.checkpointing import BinomialSchedule,CheckpointedIntegrator
from veros.core.numerics import calc_initial_conditions_kernel
from veros.routines import tracing_context

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[2]
SP=ROOT/'native-background-weak-response-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=ROOT/'native-background-weak-response-v1-cpu'
OUT.mkdir(exist_ok=False);START=time.perf_counter();LD=np.longdouble
report=dict(status='running',stage='admission',checks=[],canonical_steps=0,timestep_JVP_products=0,
            ordinary_FD_steps=0,ordinary_FD_responses=0,checkpoint_sweeps=0,control_JVP_products=0,
            terminal_JVP_products=0,control_VJP_products=0,FD=[],baseline_tangents=[],snapshot_bytes=0,
            timing=dict(snapshot_seconds=0.))


def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def scalar(value):
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2,default=scalar)+'\n')


def check(condition,name):
    report['checks'].append(dict(name=name,passed=bool(condition)));save();assert condition,name


def functions(item,names,scope):
    p=checked(item);nodes=[n for n in ast.walk(ast.parse(p.read_text())) if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


def floats(carry):
    values={n:v for n,v in carry.variables.items() if np.issubdtype(v.dtype,np.floating)}
    for diagnostic,fields in carry.diagnostics.items():
        values.update({'diagnostic_'+diagnostic+'_'+n:v for n,v in fields.items() if np.issubdtype(v.dtype,np.floating)})
    return values


def physical_check(value,name):
    report['physical_checks']=report.get('physical_checks',0)+1
    assert bool(value),name


def arrays(name,values):
    path=OUT/(name+'.npz');assert not path.exists()
    np.savez_compressed(path,**{n:np.asarray(v) for n,v in values.items()})
    report['snapshot_bytes']+=path.stat().st_size
    assert report['snapshot_bytes']<=SPEC['budget']['maximum_snapshot_bytes']
    return ref(path)


def compare(carry,item):
    a=read(item)
    current={n:np.asarray(v) for n,v in carry.variables.items()}
    for diagnostic,values in carry.diagnostics.items():
        current.update({'diagnostic_'+diagnostic+'_'+n:np.asarray(v) for n,v in values.items()})
    current.update({'carry_'+n:np.asarray(getattr(carry,n)) for n in carry._fields if n not in ('variables','diagnostics')})
    assert current.keys()==a.keys() and all(np.array_equal(current[n],a[n]) for n in a),'all150fields exact canonical replay'


report.update(producer=ref(__file__),specification=ref(SP));save()
try:
    proof=json.loads(checked(SPEC['preflight_verification']).read_text());assert proof['status']=='verified'
    preflight=json.loads(checked(proof['parent']).read_text())
    physics=json.loads(checked(SPEC['physics_verification']).read_text());assert physics['status']=='verified' and physics['temporal_gates']['passed']
    physics_parent=json.loads(checked(physics['parent']).read_text());baseline_level=physics_parent['levels'][0]
    assert baseline_level['steps']==256
    baseline_rows=[json.loads(line) for line in checked(baseline_level['journal']).read_text().splitlines()]
    for item in SPEC['native_sources']:checked(item)
    for name,digest in baseline_level['provenance']['source_sha256'].items():assert ref(REPO/name)['sha256']==digest,name
    checked(SPEC['policy']);checked(SPEC['primitive']);checked(SPEC['simulation_helper'])
    functions(SPEC['carry_helper'],{'snapshot','restore'},globals())
    calibration=json.loads(checked(SPEC['oracle_verification']).read_text());assert calibration['status']=='verified'
    checked(calibration['oracle']);cal_spec=json.loads(checked(calibration['specification']).read_text())
    solver=dict(np=np,LD=LD);functions(cal_spec['solver_helper'],{'matrix','solve','shear_source'},solver);functions(cal_spec['column_helper'],{'bank_flux'},solver)
    constants={}
    for node in ast.parse(checked(cal_spec['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),cal_spec['eos']['path'],'eval'),{},constants)
    physics_scope=dict(np=np,LD=LD,check=physical_check,brentq=brentq,spectral_reference=spectral_reference)
    functions(SPEC['physical_helper'],{'audit_pair'},physics_scope)
    def audit(a,b,settings,pe_bound):
        return physics_scope['audit_pair'](a,b,settings,dict(label='hour-response',surface_temperature_flux=float(a['forc_temp_surface'][2,2])),SPEC['physical_criteria'],solver,constants)
    policy=install();report['policy']={n:v for n,v in policy.items() if not callable(v)};assert report['policy']['helper']==SPEC['policy']
    model=simulation(dt_seconds=14.0625)
    with model.state.settings.unlock():model.state.settings.alpha_tke=1.
    prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);initial=prepared.pack(model.state)
    initial=restore(baseline_level['initial'],initial,baseline_level['carry_schema'])
    reference=read(preflight['normalization'])
    energy_reference=jnp.asarray(reference['energy']);coefficient_reference=jnp.asarray(reference['coefficient'])
    energy=energy_reference;coefficient=coefficient_reference;bank_ref=float(reference['background']);boundary_ref=reference['boundary']
    report['normalization']=preflight['normalization']
    settings=dict(model.state.settings.items());assert settings==baseline_level['settings']
    report['settings']=settings
    provenance=collect(dict(setup='native_wbank_ad_hour_v1',device='cpu'),source_directory=OUT/'sources')
    for k in ('runtime','versions','native_extensions','cpu_affinity'):assert provenance[k]==baseline_level['provenance'][k]
    report['provenance']=provenance
    functions(SPEC['response_helper'],{'controlled','features'},globals())
    point=jnp.zeros(4);start=controlled(point);compare(start,baseline_level['initial'])
    report['initial'],_=snapshot(OUT/'initial.npz',start)
    original_proof=json.loads(checked(SPEC['hour_product_verification']).read_text())
    assert original_proof['status']=='verified' and not original_proof['complete_hour_derivative_gate_passes']
    original=json.loads(checked(original_proof['parent']).read_text())
    report['reference_products']=original['native_products'];report['reference_verification']=SPEC['hour_product_verification']
    jacobian=read(original['native_products'])['jacobian']
    feature_step=jax.jit(features)

    report['stage']='ordinary_hour_differences';save()
    for control in (3,):
        for epsilon in SPEC['FD_scales']:
            responses=[]
            for sign in (1,-1):
                tag=f'FD-{control}-{epsilon}-{sign}';directory=OUT/tag;directory.mkdir()
                before=controlled(jnp.asarray(np.eye(4)[control]*epsilon*sign))
                first,_=snapshot(directory/'initial.npz',before);previous=first
                journal=directory/'steps.jsonl'
                with journal.open('x') as stream:
                    for index in range(256):
                        after,_=prepared.step(before);jax.block_until_ready(after);prepared.check_status(after)
                        report['ordinary_FD_steps']+=1;assert report['ordinary_FD_steps']<=512
                        endpoint,_=snapshot(directory/f'step-{index+1:04d}.npz',after)
                        a,b=read(previous),read(endpoint)
                        physical=audit(a,b,settings,SPEC['PE_recovery_bound_J'])
                        stream.write(json.dumps(dict(step=index+1,input=previous,endpoint=endpoint,physical=physical))+'\n');stream.flush()
                        before=after;previous=endpoint
                        if (index+1)%32==0:save()
                values=np.asarray(feature_step(after));assert np.isfinite(values).all() and np.min(values[32:48])>=0 and np.min(values[48:60])>0
                response=dict(sign=sign,initial=first,endpoint=endpoint,journal=ref(journal),features=values.tolist())
                responses.append(response);report['ordinary_FD_responses']+=1
            fd=(np.asarray(responses[0]['features'])-np.asarray(responses[1]['features']))/(2*epsilon)
            bounds=tuple((lo,hi) for _,lo,hi in SPEC['feature_groups'])
            errors=[float(np.linalg.norm(fd[a:b]-jacobian[a:b,control])) for a,b in bounds]
            norms=[float(np.linalg.norm(jacobian[a:b,control])) for a,b in bounds]
            passed=[e<=1e-8+.002*n for e,n in zip(errors,norms)]
            report['FD'].append(dict(control=control,epsilon=epsilon,errors=errors,norms=norms,groups_pass=passed,responses=responses))
            save()
    check(report['ordinary_FD_steps']==512 and report['ordinary_FD_responses']==2,'exact diagnostic counts')
    report['timestep_or_product_evaluations']=512
    report.update(status='measured',stage='complete',decision='Separate1percent-background diagnostic only. Original two-scale hour gate remains failed regardless of this result. Independent saved-array verification required.')

except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({k:report.get(k) for k in ('status','stage','seconds','canonical_steps','ordinary_FD_steps','error')}),flush=True)

if report['status']!='measured':raise SystemExit(1)
