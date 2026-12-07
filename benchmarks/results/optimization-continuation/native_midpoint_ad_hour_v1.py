"""Native midpoint tangents and complete-carry checkpoint adjoint over one hour."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.environ['JAX_PLATFORMS']='cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from native_finite_energy_policy_v1 import simulation
from native_midpoint_production_policy_v2 import install
from scipy.linalg import expm
from veros.checkpointing import BinomialSchedule,CheckpointedIntegrator
from veros.core.numerics import calc_initial_conditions_kernel
from veros.routines import tracing_context

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[2]
SP=ROOT/'native-midpoint-ad-hour-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=ROOT/'native-midpoint-ad-hour-v1-cpu'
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
    assert current.keys()==a.keys() and all(np.array_equal(current[n],a[n]) for n in a),'all145fields exact canonical replay'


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
    functions(SPEC['carry_helper'],{'snapshot'},globals())
    physical_scope=dict(np=np,LD=LD,check=lambda value,name: physical_check(value,name),checked=checked,expm=expm,ast=ast)
    functions(SPEC['physical_helper'],{'column_oracle','audit_native'},physical_scope)
    audit=physical_scope['audit_native']
    audit_column=physical_scope['column_oracle'](SPEC['column_audit'])
    solver_proof=json.loads(checked(SPEC['solver_verification']).read_text());solver=dict(np=np,LD=LD)
    functions(solver_proof['producer'],{'matrix','solve','shear_source'},solver)
    constants={}
    eos=next(item for item in SPEC['native_sources'] if item['path'].endswith('/density/linear_eq.py'))
    for node in ast.parse(checked(eos).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),eos['path'],'eval'),{},constants)
    policy=install();report['policy']={n:v for n,v in policy.items() if not callable(v)};assert report['policy']['helper']==SPEC['policy']
    model=simulation(dt_seconds=14.0625,energy_multiplier=1e4,shear_amplitude=SPEC['shear_amplitude'],prandtl=1.)
    prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);initial=prepared.pack(model.state)
    settings=dict(model.state.settings.items());assert settings==baseline_level['settings']
    report['settings']=settings
    provenance=collect(dict(setup='native_midpoint_ad_hour_v1',device='cpu'),source_directory=OUT/'sources')
    for k in ('runtime','versions','native_extensions','cpu_affinity'):assert provenance[k]==baseline_level['provenance'][k]
    report['provenance']=provenance
    functions(SPEC['response_helper'],{'controlled','features'},globals())
    point=jnp.zeros(3);start=controlled(point);compare(start,baseline_level['initial'])
    report['initial'],_=snapshot(OUT/'initial.npz',start)
    directions=[jax.jvp(controlled,(point,),(jnp.eye(3)[i],))[1] for i in range(3)]
    report['control_JVP_products']=3
    report['initial_directions']=[arrays('initial-direction-'+str(i),floats(direction)) for i,direction in enumerate(directions)]
    feature_step=jax.jit(features)
    seed=np.cos(np.arange(92)+.5);seed/=np.linalg.norm(seed)
    terminal=lambda carry:jnp.vdot(jnp.asarray(seed),feature_step(carry))
    driver=CheckpointedIntegrator(prepared,terminal_objective=terminal,reverse_compiler_options={'xla_backend_optimization_level':0})

    def reverse(count,expected,observer,tag,expected_columns):
        result=driver.value_and_grad(start,n_steps=count,schedule=BinomialSchedule(count,ram_checkpoints=16),
                                    checkpoint_device=jax.devices('cpu')[0],observer=observer)
        report['checkpoint_sweeps']+=1
        compare(result.final,expected)
        values=floats(result.gradient)
        _,pullback=jax.vjp(controlled,point)
        gradient=np.asarray(pullback(result.gradient)[0]);report['control_VJP_products']+=1
        measurement=dict(value=float(result.value),gradient=gradient.tolist(),statistics=result.statistics,
                         carry_gradient=arrays(tag+'-carry-gradient',values),
                         endpoint=snapshot(OUT/(tag+'-endpoint.npz'),result.final)[0])
        report[tag+'_checkpoint_measurement']=measurement;save()
        assert all(np.isfinite(np.asarray(v)).all() for v in values.values()),'all floating checkpoint cotangents finite'
        assert np.allclose(gradient,seed@expected_columns,rtol=1e-5,atol=1e-9),'native checkpoint transpose'
        expected_stats=SPEC['checkpoint_counts'][str(count)]
        assert all(result.statistics[key]==value for key,value in expected_stats.items()),'validated schedule counts including reverse primal recomputation'
        assert result.statistics['peak_ram_checkpoints']<=16
        return measurement


    report['stage']='checkpoint_firststep_admission';save()
    columns=[]
    for i in range(3):
        row=next(r for r in preflight['products'] if r['kind']=='JVP' and r['index']==i)
        columns.append(read(row['arrays'])['tangent'])
    first_columns=np.stack(columns,axis=1)
    report['firststep_reverse']=reverse(1,baseline_rows[0]['endpoint'],lambda i,c:compare(c,baseline_rows[i]['endpoint']),'firststep',first_columns)
    first_features=read(preflight['baseline_features'])['values']
    check(np.isclose(report['firststep_reverse']['value'],seed@first_features,rtol=1e-10,atol=1e-9),'checkpoint firststep scalar replay and transpose admission')

    report['stage']='canonical_hour_tangents';save()
    tangent_step=jax.jit(lambda c,d:jax.jvp(lambda value:prepared.step(value)[0],(c,),(d,)))
    carry=start
    for index in range(256):
        directions=[tangent_step(carry,direction)[1] for direction in directions]
        report['timestep_JVP_products']+=3
        carry,_=prepared.step(carry);jax.block_until_ready(carry);prepared.check_status(carry)
        report['canonical_steps']+=1;compare(carry,baseline_rows[index]['endpoint'])
        values={f'c{i}__{name}':value for i,direction in enumerate(directions) for name,value in floats(direction).items()}
        report['baseline_tangents'].append(dict(step=index+1,arrays=arrays(f'tangent-{index+1:04d}',values)))
        if (index+1)%16==0:save()
    report['canonical_endpoint'],_=snapshot(OUT/'canonical-endpoint.npz',carry)
    baseline=np.asarray(feature_step(carry));columns=[]
    for direction in directions:
        primal,tangent=jax.jvp(feature_step,(carry,),(direction,))
        assert np.allclose(primal,baseline,rtol=1e-10,atol=1e-9)
        columns.append(np.asarray(tangent));report['terminal_JVP_products']+=1
    jacobian=np.stack(columns,axis=1);assert np.isfinite(jacobian).all()
    report['native_products']=arrays('native-products',dict(baseline=baseline,jacobian=jacobian,seed=seed))
    report['stage']='checkpoint_hour_reverse';save()
    report['hour_reverse']=reverse(256,baseline_level['final'],lambda i,c:compare(c,baseline_rows[i]['endpoint']),'hour',jacobian)
    check(np.isclose(report['hour_reverse']['value'],seed@baseline,rtol=1e-10,atol=1e-9),'checkpoint hour scalar replay and transpose')

    report['stage']='ordinary_hour_differences';save()
    for control in range(3):
        for epsilon in SPEC['FD_scales']:
            responses=[]
            for sign in (1,-1):
                tag=f'FD-{control}-{epsilon}-{sign}';directory=OUT/tag;directory.mkdir()
                before=controlled(jnp.asarray(np.eye(3)[control]*epsilon*sign))
                first,_=snapshot(directory/'initial.npz',before);previous=first
                journal=directory/'steps.jsonl'
                with journal.open('x') as stream:
                    for index in range(256):
                        after,_=prepared.step(before);jax.block_until_ready(after);prepared.check_status(after)
                        report['ordinary_FD_steps']+=1;assert report['ordinary_FD_steps']<=3072
                        endpoint,_=snapshot(directory/f'step-{index+1:04d}.npz',after)
                        a,b=read(previous),read(endpoint)
                        physical=audit(a,b,settings,b['K_diss_v'],solver,solver['shear_source'],audit_column,constants,LD(SPEC['PE_recovery_bound_J']))
                        stream.write(json.dumps(dict(step=index+1,input=previous,endpoint=endpoint,physical=physical))+'\n');stream.flush()
                        before=after;previous=endpoint
                        if (index+1)%32==0:save()
                values=np.asarray(feature_step(after));assert np.isfinite(values).all() and np.min(values[32:48])>=0 and np.min(values[48:60])>0
                response=dict(sign=sign,initial=first,endpoint=endpoint,journal=ref(journal),features=values.tolist())
                responses.append(response);report['ordinary_FD_responses']+=1
            fd=(np.asarray(responses[0]['features'])-np.asarray(responses[1]['features']))/(2*epsilon)
            bounds=((0,16),(16,32),(32,48),(48,60),(60,76),(76,92))
            errors=[float(np.linalg.norm(fd[a:b]-jacobian[a:b,control])) for a,b in bounds]
            norms=[float(np.linalg.norm(jacobian[a:b,control])) for a,b in bounds]
            passed=[e<=1e-8+.002*n for e,n in zip(errors,norms)]
            report['FD'].append(dict(control=control,epsilon=epsilon,errors=errors,norms=norms,groups_pass=passed,responses=responses))
            save();check(all(passed),f'original full-hour groups {control} {epsilon}')
    check(report['canonical_steps']==256 and report['timestep_JVP_products']==768 and report['checkpoint_sweeps']==2
          and report['ordinary_FD_steps']==3072 and report['ordinary_FD_responses']==12,'exact stage counts')
    total=report['canonical_steps']+report['timestep_JVP_products']+report['ordinary_FD_steps']+sum(sum(report[tag+'_checkpoint_measurement']['statistics'][key] for key in ('forward_steps','recomputed_steps','reverse_steps')) for tag in ('firststep','hour'))
    report['timestep_or_product_evaluations']=total
    check(total==SPEC['budget']['maximum_timestep_or_product_evaluations'],'authoritative total timestep/product count')
    report.update(status='measured',stage='complete',decision='Full-hour native midpoint tangents/checkpoint adjoint and original FD groups pass for three controls and92features. Independent full-carry/observer/physical reconstruction is required; no useful optimizer-scale, broader physics or adoption claim.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({k:report.get(k) for k in ('status','stage','seconds','canonical_steps','ordinary_FD_steps','error')}),flush=True)
