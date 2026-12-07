"""Bounded timing admission and native common-hour transported-bank accuracy."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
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
from native_finite_energy_policy_v1 import simulation
from native_midpoint_transport_policy_v4 import install
from native_wbank_spectral_audit_v1 import build_auditor

B=Path(__file__).resolve().parent
REPO=B.parents[2]
SP=Path(sys.argv[1]).resolve();assert SP.parent==B
SPEC=json.loads(SP.read_text());OUT=B/SPEC['output_directory']
assert OUT.parent==B;OUT.mkdir(exist_ok=False)
START=time.perf_counter();LD=np.longdouble
report=dict(status='running',stage='admission',mode=SPEC['mode'],levels=[],new_native_steps=0,
            reused_native_steps=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),physical_checks=0)


def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def scalar(value):
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def functions(item,names,scope):
    path=checked(item);nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)


def check(value,name):
    report['physical_checks']+=1;assert bool(value),name


def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2,default=scalar)+'\n')


def allocation(rows):
    totals={n:float(sum(LD(r['physical'][n]) for r in rows)) for n in ('PE_gain_J','actual_mixing_work_J','TKE_heat_J','physical_shear_J','KE_change_J','BE_heat_J','independent_recovery_bound_J','net_transport_J')}
    totals.update(initial_bank_J=rows[0]['physical']['initial_bank_J'],remaining_TKE_J=rows[-1]['physical']['remaining_TKE_J'])
    totals['per_interface_import_J']=[float(sum(LD(r['physical']['per_interface_import_J'][i]) for r in rows)) for i in range(4)]
    check(abs(totals['PE_gain_J']-totals['actual_mixing_work_J'])<=len(rows)*SPEC['PE_recovery_bound_J'],'whole response actual work and PE')
    check(abs(totals['initial_bank_J']+totals['physical_shear_J']-totals['PE_gain_J']-totals['TKE_heat_J']-totals['remaining_TKE_J'])<=totals['independent_recovery_bound_J'],'whole response energy recovery')
    return totals


report.update(producer=ref(__file__),specification=ref(SP));save()
try:
    for key in ('policy','primitive','simulation_helper','oracle'):checked(SPEC[key])
    for item in SPEC['native_sources']:checked(item)
    oracle_proof=json.loads(checked(SPEC['oracle_verification']).read_text());assert oracle_proof['status']=='verified' and oracle_proof['oracle']==SPEC['oracle']
    mechanism_proof=json.loads(checked(SPEC['mechanism_verification']).read_text());assert mechanism_proof['status']=='verified'
    mechanism=json.loads(checked(mechanism_proof['parent']).read_text())
    first=next(c for c in mechanism['cases'] if c['label']=='empty-coupled')
    original=read(first['initial']);schema=first['carry_schema']
    spectral=json.loads(checked(oracle_proof['specification']).read_text())
    audit,_=build_auditor(spectral['physical_helper'],spectral['column_helper'],spectral['solver_helper'],spectral['eos'],check,checked)
    functions(SPEC['carry_helper'],{'snapshot','restore'},globals())
    functions(SPEC['allocation_helper'],{'source_gates'},globals())
    gate_scope=dict(np=np,LD=LD);functions(SPEC['gate_helper'],{'gates'},gate_scope)
    report['policy']={k:v for k,v in install().items() if not callable(v)}
    assert report['policy']['helper']==SPEC['policy'] and report['policy']['primitive']==SPEC['primitive']
    for level_index,count in enumerate(SPEC['levels']):
        setup_started=time.perf_counter();dt=3600/count
        model=simulation(dt_seconds=dt,energy_multiplier=SPEC['energy_multiplier'],shear_amplitude=SPEC['shear_amplitude'],prandtl=1.)
        with model.state.settings.unlock():model.state.settings.alpha_tke=1.
        prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
        carry=prepared.pack(model.state);carry=restore(first['initial'],carry,schema)
        settings=dict(model.state.settings.items())
        for name,value in settings.items():
            if name not in ('dt_mom','dt_tracer','runlen'):assert value==first['settings'][name],name
        directory=OUT/f'steps-{count}';directory.mkdir()
        provenance=collect(dict(setup='native_wbank_hour_v1',device='cpu'),source_directory=directory/'sources')
        for key in ('runtime','versions','native_extensions','cpu_affinity'):assert provenance[key]==first['provenance'][key],key
        for name,digest in first['provenance']['source_sha256'].items():assert ref(REPO/name)['sha256']==digest,name
        rows=[];start=0;last=first['initial']
        if level_index==0:
            if SPEC['mode']=='pilot':
                physical=audit(original,read(first['endpoint']),settings,SPEC['PE_recovery_bound_J'])
                rows=[dict(step=1,input=first['initial'],endpoint=first['endpoint'],physical=physical,reused=True)]
            else:
                pilot_proof=json.loads(checked(SPEC['pilot_verification']).read_text());assert pilot_proof['status']=='verified' and pilot_proof['whole_batch_admitted']
                pilot=json.loads(checked(pilot_proof['parent']).read_text())
                prefix=pilot['levels'][0];assert prefix['settings']==settings and prefix['initial']==first['initial']
                rows=[dict(json.loads(line),reused=True) for line in checked(prefix['journal']).read_text().splitlines()]
                assert len(rows)==17
            start=len(rows);last=rows[-1]['endpoint'];carry=restore(last,carry,schema)
        report['reused_native_steps']+=start
        parameters,inputs=prepared.validate_parameters(None),prepared.validate_step_inputs(None)
        executable=prepared._compiled_step.lower(carry,parameters,inputs).compile()
        setup_seconds=time.perf_counter()-setup_started
        end=SPEC['pilot_end_step'] if SPEC['mode']=='pilot' else count
        level=dict(steps=count,dt_seconds=dt,completed_steps=start,settings=settings,provenance=provenance,
                   initial=first['initial'],carry_schema=schema,setup_compile_seconds=setup_seconds,cycle_seconds=[])
        report['levels'].append(level);report['stage']=f'level-{count}'
        journal=directory/'steps.jsonl'
        with journal.open('x') as stream:
            for row in rows:stream.write(json.dumps(row)+'\n')
            stream.flush()
            for index in range(start,end):
                cycle=time.perf_counter();prepared.check_configuration()
                carry,_=executable(carry,parameters,inputs);jax.block_until_ready(carry);prepared.check_status(carry)
                report['new_native_steps']+=1;assert report['new_native_steps']<=SPEC['budget']['maximum_new_native_steps']
                endpoint,actual_schema=snapshot(directory/f'step-{index+1:04d}.npz',carry);assert actual_schema==schema
                a,b=read(last),read(endpoint)
                check(float(b['time'])==(index+1)*dt and int(b['itt'])==index+1,'requested native clock')
                physical=audit(a,b,settings,SPEC['PE_recovery_bound_J'])
                row=dict(step=index+1,input=last,endpoint=endpoint,physical=physical,reused=False)
                rows.append(row);stream.write(json.dumps(row)+'\n');stream.flush();last=endpoint
                level['cycle_seconds'].append(time.perf_counter()-cycle);level['completed_steps']=index+1
                if (index+1)%16==0:save()
        level.update(journal=ref(journal),final=last,allocation=allocation(rows),
            maximum_root_residual=max(r['physical']['maximum_root_residual'] for r in rows),
            maximum_internal_cap_fraction=max(r['physical']['maximum_internal_cap_fraction'] for r in rows),
            maximum_bank_relative_error=max(r['physical']['maximum_bank_relative_error'] for r in rows))
        initial_n=original['Nsqr'][2:4,2:4,:-1,int(original['tau'])]
        final=read(last)
        level['stratification_change']=float(np.max(abs(final['Nsqr'][2:4,2:4,:-1,int(final['tau'])]/initial_n-1)))
        save()
    assert report['new_native_steps']==SPEC['budget']['maximum_new_native_steps']
    if SPEC['mode']=='pilot':
        level=report['levels'][0];rate=max(2*float(np.mean(level['cycle_seconds'])),max(level['cycle_seconds']))
        forecast=15+SPEC['admission']['remaining_native_steps']*rate+3*level['setup_compile_seconds']
        report.update(projected_remaining_guarded_seconds=forecast,whole_batch_admitted=bool(forecast<=SPEC['admission']['maximum_remaining_guarded_seconds']))
    else:
        allocations=[v['allocation'] for v in report['levels']]
        gates=gate_scope['gates'](allocations,allocations[-1]);gates.pop('hourly_comparison')
        gates['scope']='Native V4 transported-bank common-hour original-resolution allocation only. No single3600scomparison rerun; all original coarse failures retained.'
        report.update(temporal_gates=gates,source_transfer_gates=source_gates(allocations))
    report.update(status='measured',stage='complete',decision='Read timing admission or original common-hour numerical gates after independent saved reconstruction. No transported-bank AD, changed acceptance criterion or global adoption claim.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({k:report.get(k) for k in ('status','mode','stage','new_native_steps','reused_native_steps','whole_batch_admitted','seconds','error')}),flush=True)
