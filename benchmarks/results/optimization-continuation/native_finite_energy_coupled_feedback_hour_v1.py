"""Common-hour accuracy with appreciable stratification feedback."""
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
from native_finite_energy_coupled_policy_v3 import install

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[2]
SP=ROOT/'native-finite-energy-coupled-feedback-hour-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=ROOT/'native-finite-energy-coupled-feedback-hour-v1-cpu'
OUT.mkdir(exist_ok=False)
START=time.perf_counter()
LD=np.longdouble
report=dict(status='running',stage='admission',producer=None,specification=None,levels=[],new_native_steps=0,
            reused_native_steps=1,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),physical_checks=0)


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


def allocation(initial,final,rows,settings):
    bank=rows[0]['physical']['initial_bank_J']
    work=sum(LD(r['physical']['work_J']) for r in rows)
    heat=sum(LD(r['physical']['heat_J']) for r in rows)
    pe=sum(LD(r['physical']['PE_gain_J']) for r in rows)
    remaining=rows[-1]['physical']['remaining_bank_J']
    bound=LD(SPEC['PE_recovery_bound_J'])*len(rows)
    assert abs(pe-work)<=bound
    assert abs(bank-work-heat-remaining)<=LD('1e-12')*bank
    return dict(initial_bank_J=bank,actual_mixing_work_J=float(work),PE_gain_J=float(pe),TKE_heat_J=float(heat),
                remaining_TKE_J=remaining,BE_heat_J=0.,independent_recovery_bound_J=float(bound))


def feedback_metrics(a,b,initial):
    t0,t1,ti=int(a['tau']),int(b['tau']),int(initial['tau'])
    n0=initial['Nsqr'][2:4,2:4,:-1,ti].astype(LD)
    n1=b['Nsqr'][2:4,2:4,:-1,t1].astype(LD)
    incoming=a['Nsqr'][2:4,2:4,:-1,t0].astype(LD)
    length=np.sqrt(2*a['tke'][2:4,2:4,:-1,t0].astype(LD))/np.sqrt(np.maximum(LD('1e-12'),incoming))
    upper=np.minimum(-a['zw'][:-1].astype(LD)+a['dzw'][:-1].astype(LD)/2,a['ht'][2:4,2:4,None].astype(LD)+a['zw'][:-1].astype(LD))
    return dict(maximum_relative_buoyancy_change=float(np.max(abs((n1-n0)/n0))),
                input_internal_length_maximum_cap_fraction=float(np.max(length/upper)))


report.update(producer=ref(__file__),specification=ref(SP))
save()
try:
    for item in SPEC['native_sources']:checked(item)
    checked(SPEC['policy']);checked(SPEC['simulation_helper'])
    pilot=json.loads(checked(SPEC['pilot']).read_text())
    verified=json.loads(checked(SPEC['pilot_verification']).read_text())
    assert verified['status']=='verified' and verified['full_hour_accuracy_established'] is False
    reference=json.loads(checked(SPEC['temporal_reference']).read_text())
    previous=json.loads(checked(reference['parent']).read_text())
    schema=previous['levels'][0]['carry_schema']
    # Frozen complete-carry serialization/restoration is shared with the original experiment.
    functions(SPEC['carry_helper'],{'snapshot','restore'},globals())
    functions(SPEC['physical_helper'],{'audit'},globals())
    solver_proof=json.loads(checked(SPEC['solver_verification']).read_text())
    solver=dict(np=np,LD=LD)
    functions(solver_proof['producer'],{'matrix','solve'},solver)
    gate_scope=dict(np=np,LD=LD)
    functions(SPEC['gate_helper'],{'gates'},gate_scope)
    report['policy']=install()
    assert report['policy']['helper']==SPEC['policy']
    original=read(SPEC['original_initial'])
    level_allocations=[]
    for level_index,count in enumerate(SPEC['levels']):
        dt=3600/count
        model=simulation(dt_seconds=dt,energy_multiplier=SPEC['energy_multiplier'],prandtl=1.)
        prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
        carry=prepared.pack(model.state)
        settings=dict(model.state.settings.items())
        expected=pilot['settings']
        for name,value in settings.items():
            if name not in ('dt_mom','dt_tracer','runlen'):assert value==expected[name],name
        assert list(carry.variables.fields())==schema['variables']
        for name,value in carry.variables.items():
            expected_value=original[name]*SPEC['energy_multiplier'] if name=='tke' else original[name]
            assert np.array_equal(np.asarray(value),expected_value),name
        directory=OUT/f'steps-{count}';directory.mkdir()
        initial,actual_schema=snapshot(directory/'initial.npz',carry)
        assert actual_schema==schema
        provenance=collect(dict(setup='native_coupled_energy_temporal_v1',device='cpu'),source_directory=directory/'sources')
        for key in ('runtime','versions','native_extensions','cpu_affinity'):
            assert provenance[key]==previous['levels'][0]['provenance'][key],key
        level=dict(steps=count,dt_seconds=dt,settings=settings,provenance=provenance,carry_schema=schema,
                   initial=initial,new_native_steps=0)
        report['levels'].append(level)
        rows=[];start=0;last=initial
        report['stage']=f'preflight-{count}'
        if level_index==0:
            rows.append(dict(step=1,input=pilot['initial'],endpoint=pilot['endpoint'],physical=verified['physical'],reused=True))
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
                physical=audit(a,b,settings,LD(SPEC['PE_recovery_bound_J']),solver)
                feedback=feedback_metrics(a,b,read(initial))
                assert feedback['input_internal_length_maximum_cap_fraction']<1
                row=dict(step=index+1,input=last,endpoint=endpoint,physical=physical,feedback=feedback,reused=False)
                rows.append(row);stream.write(json.dumps(row)+'\n');stream.flush();last=endpoint
                if (index+1)%16==0:save()
        assert len(rows)==count and float(carry.variables.time)==3600 and int(carry.variables.itt)==count
        level.update(journal=ref(journal),final=last,allocation=allocation(initial,last,rows,settings),
                     maximum_root_residual=max(r['physical']['root_maximum_error'] for r in rows),
                     maximum_bank_relative_error=max(r['physical']['bank_relative_error'] for r in rows))
        level['feedback']=feedback_metrics(read(last),read(last),read(initial))
        level_allocations.append(level['allocation']);save()
    report['stage']='hourly_comparison'
    model=simulation(dt_seconds=3600.,energy_multiplier=SPEC['energy_multiplier'],prandtl=1.)
    prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    carry=prepared.pack(model.state);settings=dict(model.state.settings.items())
    for name,value in carry.variables.items():
        expected_value=original[name]*SPEC['energy_multiplier'] if name=='tke' else original[name]
        assert np.array_equal(np.asarray(value),expected_value),name
    hourly_initial,hourly_schema=snapshot(OUT/'hourly-initial.npz',carry)
    assert hourly_schema==schema
    carry,_=prepared.step(carry);jax.block_until_ready(carry);prepared.check_status(carry)
    report['new_native_steps']+=1
    assert report['new_native_steps']==SPEC['budget']['maximum_new_native_steps']
    hourly_endpoint,hourly_schema=snapshot(OUT/'hourly-endpoint.npz',carry)
    a,b=read(hourly_initial),read(hourly_endpoint)
    physical=audit(a,b,settings,LD(SPEC['PE_recovery_bound_J']),solver)
    hourly_allocation=dict(PE_gain_J=physical['PE_gain_J'],TKE_heat_J=physical['heat_J'],BE_heat_J=0.,remaining_TKE_J=physical['remaining_bank_J'])
    report['hourly_comparison']=dict(initial=hourly_initial,endpoint=hourly_endpoint,settings=settings,physical=physical,
                                    feedback=feedback_metrics(a,b,a))
    report.update(status='measured',stage='complete',temporal_gates=gate_scope['gates'](level_allocations,hourly_allocation),
                  original_hourly_failure=reference['temporal_gates']['hourly_comparison'],
                  appreciable_feedback_target_passes=all(level['feedback']['maximum_relative_buoyancy_change']>=SPEC['target_relative_buoyancy_change'] for level in report['levels']),
                  decision='Read unchanged temporal gates, then independently reconstruct saved trajectories before any physical adoption or new horizon.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({k:report.get(k) for k in ('status','stage','new_native_steps','seconds','error')}),flush=True)
