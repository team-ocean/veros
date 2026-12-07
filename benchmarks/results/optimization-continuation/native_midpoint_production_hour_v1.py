"""Native midpoint common-hour accuracy with complete saved carries."""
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

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[2]
SP=ROOT/'native-midpoint-production-hour-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=ROOT/'native-midpoint-production-hour-v1-cpu'
OUT.mkdir(exist_ok=False)
START=time.perf_counter()
LD=np.longdouble
report=dict(status='running',stage='admission',producer=None,specification=None,levels=[],new_native_steps=0,
            reused_native_steps=2,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),physical_checks=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:
        return {n:data[n] for n in data.files}


def json_scalar(value):
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2,default=json_scalar)+'\n')


def functions(item,names,scope):
    source=checked(item)
    nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),scope)


def check(value,name):
    report['physical_checks']+=1
    assert bool(value),name


def physical_check(value,name):
    report['physical_checks']+=1
    assert bool(value),name


def credit_archive(path,value):
    assert not path.exists();np.savez_compressed(path,rate=value)
    report['snapshot_bytes']+=path.stat().st_size
    assert report['snapshot_bytes']<=SPEC['budget']['maximum_snapshot_bytes']
    return ref(path)


def allocation(initial,final,rows,settings):
    bank=rows[0]['physical']['initial_bank_J'];remaining=rows[-1]['physical']['remaining_TKE_J']
    quantities={name:sum(LD(r['physical'][name]) for r in rows) for name in ('actual_mixing_work_J','TKE_heat_J','PE_gain_J','physical_shear_J','BE_heat_J','KE_change_J','independent_recovery_bound_J')}
    pe_bound=LD(SPEC['PE_recovery_bound_J'])*len(rows)
    assert abs(quantities['PE_gain_J']-quantities['actual_mixing_work_J'])<=pe_bound
    assert abs(bank+quantities['physical_shear_J']-quantities['actual_mixing_work_J']-quantities['TKE_heat_J']-remaining)<=quantities['independent_recovery_bound_J']
    return dict(initial_bank_J=bank,actual_mixing_work_J=float(quantities.pop('actual_mixing_work_J')),remaining_TKE_J=remaining,
                independent_recovery_bound_J=float(quantities.pop('independent_recovery_bound_J')),PE_recovery_bound_J=float(pe_bound),
                **{name:float(value) for name,value in quantities.items()})


def source_gates(levels):
    output=dict(comparisons=[],passed=True)
    bank=LD(levels[0]['initial_bank_J'])
    for name in ('physical_shear_J','KE_change_J'):
        d0,d1=(abs(LD(levels[i+1][name])-LD(levels[i][name])) for i in (0,1))
        floor0=sum(LD(r['independent_recovery_bound_J']) for r in levels[:2]);floor1=sum(LD(r['independent_recovery_bound_J']) for r in levels[1:])
        resolved=bool(d0>floor0 and d1>floor1);order=float(np.log2(d0/d1)) if resolved else None
        passed=bool(d1<=LD('.01')*bank and (not resolved or order>=.8))
        output['comparisons'].append(dict(quantity=name,fine_difference_J=float(d1),fine_difference_initial_bank_fraction=float(d1/bank),order_resolved=resolved,observed_order=order,passed=passed))
        output['passed'] &= passed
    return output


def feedback_metrics(a,b,initial):
    t0,t1,ti=int(a['tau']),int(b['tau']),int(initial['tau'])
    n0=initial['Nsqr'][2:4,2:4,:-1,ti].astype(LD)
    n1=b['Nsqr'][2:4,2:4,:-1,t1].astype(LD)
    incoming=a['Nsqr'][2:4,2:4,:-1,t0].astype(LD)
    length=np.sqrt(2*a['tke'][2:4,2:4,:-1,t0].astype(LD))/np.sqrt(np.maximum(LD('1e-12'),incoming))
    upper=np.minimum(-a['zw'][:-1].astype(LD)+a['dzw'][:-1].astype(LD)/2,a['ht'][2:4,2:4,None].astype(LD)+a['zw'][:-1].astype(LD))
    return dict(maximum_relative_buoyancy_change=float(np.max(abs((n1-n0)/n0))),
                input_internal_length_maximum_cap_fraction=float(np.max(length/upper)),input_internal_cap_count=int(np.sum(length>=upper)))


report.update(producer=ref(__file__),specification=ref(SP))
save()
try:
    for item in SPEC['native_sources']:checked(item)
    checked(SPEC['policy']);checked(SPEC['simulation_helper'])
    pilot_report=json.loads(checked(SPEC['pilot']).read_text())
    pilot=next(r for r in pilot_report['cases'] if r['label']=='predicted_shear')
    verified=json.loads(checked(SPEC['pilot_verification']).read_text())
    assert verified['status']=='verified' and len(verified['cases'])==2
    reference=json.loads(checked(SPEC['temporal_reference']).read_text())
    assert reference['status']=='verified' and reference['temporal_gates']['passed']
    schema=pilot['carry_schema']
    column_report=json.loads(checked(SPEC['column_report']).read_text())
    # Frozen complete-carry serialization/restoration is shared with the original experiment.
    functions(SPEC['carry_helper'],{'snapshot','restore'},globals())
    physical_scope=dict(np=np,LD=LD,check=lambda value,name: physical_check(value,name),checked=checked,expm=expm,ast=ast)
    functions(SPEC['physical_helper'],{'column_oracle','audit_native'},physical_scope)
    audit=physical_scope['audit_native']
    audit_column=physical_scope['column_oracle'](SPEC['column_audit'])
    solver_proof=json.loads(checked(SPEC['solver_verification']).read_text())
    solver=dict(np=np,LD=LD)
    functions(solver_proof['producer'],{'matrix','solve'},solver)
    gate_scope=dict(np=np,LD=LD)
    functions(SPEC['gate_helper'],{'gates'},gate_scope)
    policy=install()
    report['policy']={name:value for name,value in policy.items() if not callable(value)}
    assert report['policy']['helper']==SPEC['policy']
    original=read(SPEC['original_initial'])
    source_oracle=dict(np=np,LD=LD)
    functions(solver_proof['producer'],{'shear_source'},source_oracle)
    constants={}
    eos=next(item for item in SPEC['native_sources'] if item['path'].endswith('/density/linear_eq.py'))
    for node in ast.parse(checked(eos).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),eos['path'],'eval'),{},constants)
    level_allocations=[]
    for level_index,count in enumerate(SPEC['levels']):
        dt=3600/count
        model=simulation(dt_seconds=dt,energy_multiplier=SPEC['energy_multiplier'],shear_amplitude=SPEC['shear_amplitude'],prandtl=1.)
        prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
        carry=prepared.pack(model.state)
        settings=dict(model.state.settings.items())
        expected=pilot['settings']
        for name,value in settings.items():
            if name not in ('dt_mom','dt_tracer','runlen'):assert value==expected[name],name
        assert list(carry.variables.fields())==schema['variables']
        for name,value in carry.variables.items():
            expected_value=original[name]
            assert np.array_equal(np.asarray(value),expected_value),name
        directory=OUT/f'steps-{count}';directory.mkdir()
        initial,actual_schema=snapshot(directory/'initial.npz',carry)
        assert actual_schema==schema
        provenance=collect(dict(setup='native_midpoint_production_hour_v1',device='cpu'),source_directory=directory/'sources')
        for key in ('runtime','versions','native_extensions','cpu_affinity'):
            assert provenance[key]==pilot['provenance'][key],key
        column_saved=read(next(v['trajectory'] for v in column_report['levels'] if v['steps']==count))
        level=dict(steps=count,dt_seconds=dt,settings=settings,provenance=provenance,carry_schema=schema,
                   initial=initial,new_native_steps=0)
        report['levels'].append(level)
        rows=[];start=0;last=initial
        report['stage']=f'preflight-{count}'
        if level_index==0:
            rows.append(dict(step=1,input=pilot['initial'],endpoint=pilot['endpoint'],physical=next(r for r in verified['cases'] if r['label']=='predicted_shear')['summary'],credited_source=pilot['credited_source'],reused=True))
            carry=restore(pilot['endpoint'],carry,schema)
            assert float(carry.variables.time)==SPEC['preflight_dt_seconds'] and int(carry.variables.itt)==1
            last=pilot['endpoint'];start=1
            level['prefix']=dict(steps=1,full_carry_restored_bitwise=True,report=SPEC['pilot_verification'])
        parameters=prepared.validate_parameters(None);inputs=prepared.validate_step_inputs(None)
        executable=prepared._compiled_step.lower(carry,parameters,inputs).compile()
        journal=directory/'steps.jsonl'
        report['stage']=f'integration-{count}'
        with journal.open('x') as stream:
            for row in rows:stream.write(json.dumps(row)+'\n')
            stream.flush()
            for index in range(start,count):
                prepared.check_configuration()
                carry,_=executable(carry,parameters,inputs);jax.block_until_ready(carry);prepared.check_status(carry)
                report['new_native_steps']+=1;level['new_native_steps']+=1
                assert report['new_native_steps']<=SPEC['budget']['maximum_new_native_steps']
                endpoint,saved_schema=snapshot(directory/f'step-{index+1:04d}.npz',carry)
                assert saved_schema==schema
                a,b=read(last),read(endpoint)
                assert float(b['time']-a['time'])==dt and int(b['itt'])==index+1
                assert a.keys()==b.keys() and all(np.isfinite(v).all() for v in b.values())
                native=prepared.replace_variables(carry,tau=jnp.asarray(int(a['tau'])),taup1=carry.variables.tau)
                credited=np.asarray(policy['physical_shear'](prepared._make_state(native.variables)))
                source_item=credit_archive(directory/f'credit-{index+1:04d}.npz',credited)
                physical=audit(a,b,settings,credited,solver,source_oracle['shear_source'],audit_column,constants,LD(SPEC['PE_recovery_bound_J']))
                expected_column=column_saved['states'][index+1]
                column_errors={}
                for feature,name in enumerate(('temp','salt','u','v','tke','Nsqr')):
                    actual=b[name][2:4,2:4,:,int(b['tau'])]
                    tolerance=1e-15 if name=='tke' else 1e-14 if name=='Nsqr' else 1e-11
                    assert np.allclose(actual,expected_column[feature],rtol=1e-11,atol=tolerance),('column trajectory',count,index+1,name)
                    column_errors[name]=float(np.max(abs(actual-expected_column[feature])))
                feedback=feedback_metrics(a,b,original)
                row=dict(step=index+1,input=last,endpoint=endpoint,physical=physical,feedback=feedback,column_maximum_absolute_errors=column_errors,credited_source=source_item,reused=False)
                rows.append(row);stream.write(json.dumps(row)+'\n');stream.flush();last=endpoint
                if (index+1)%16==0:save()
        assert len(rows)==count and float(carry.variables.time)==3600 and int(carry.variables.itt)==count
        level.update(journal=ref(journal),final=last,allocation=allocation(initial,last,rows,settings),
                     maximum_root_residual=max(r['physical']['maximum_root_residual'] for r in rows),
                     maximum_bank_relative_error=max(r['physical']['maximum_bank_relative_error'] for r in rows))
        level['feedback']=feedback_metrics(read(last),read(last),read(initial))
        level_allocations.append(level['allocation']);save()
    report['stage']='hourly_comparison'
    hourly=next(r for r in pilot_report['cases'] if r['label']=='hourly_shear')
    physical=next(r for r in verified['cases'] if r['label']=='hourly_shear')['summary']
    hourly_allocation={name:physical[name] for name in ('PE_gain_J','TKE_heat_J','BE_heat_J','remaining_TKE_J')}
    report['hourly_comparison']=dict(initial=hourly['initial'],endpoint=hourly['endpoint'],settings=hourly['settings'],physical=physical,
                                    credited_source=hourly['credited_source'],reused=True,report=SPEC['pilot_verification'])
    assert report['new_native_steps']==SPEC['budget']['maximum_new_native_steps']
    report.update(status='measured',stage='complete',temporal_gates=gate_scope['gates'](level_allocations,hourly_allocation),
                  column_hourly_comparison=reference['temporal_gates']['hourly_comparison'],
                  source_transfer_gates=source_gates(level_allocations),
                  decision='Native midpoint hour completes at original resolutions with full-carry physics and column trajectory monitors. Independent saved-state reconstruction of unchanged temporal/source gates is required before sensitivity work; no physical adoption follows.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({k:report.get(k) for k in ('status','stage','new_native_steps','seconds','error')}),flush=True)
