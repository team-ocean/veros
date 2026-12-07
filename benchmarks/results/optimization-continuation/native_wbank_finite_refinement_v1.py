"""Refine the declared smaller shear trial without repeating its coarse run."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
os.environ['JAX_PLATFORMS'] = 'cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from native_wbank_spectral_audit_v1 import build_auditor
from benchmarks.ad_demos.provenance import collect
from native_finite_energy_policy_v1 import simulation
from native_midpoint_transport_policy_v4 import install

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
SP = ROOT/'native-wbank-finite-refinement-v1-specification.json'
SPEC = json.loads(SP.read_text())
OUT = ROOT/'native-wbank-finite-refinement-v1-cpu'
OUT.mkdir(exist_ok=False)
START = time.perf_counter()
LD = np.longdouble
report = dict(status='running', stage='admission', levels=[], new_native_steps=0, AD_calls=0,
              snapshot_bytes=0, timing=dict(snapshot_seconds=0.), physical_checks=0)


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path']) == item, item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item), allow_pickle=False) as data:
        return {n:data[n] for n in data.files}


def scalar(value):
    if isinstance(value, np.generic): return value.item()
    raise TypeError(type(value).__name__)


def save():
    report['seconds'] = time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report, indent=2, default=scalar)+'\n')


def functions(item, names, scope):
    path = checked(item)
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)


def check(condition, name):
    report['physical_checks'] += 1
    assert bool(condition), name


report.update(producer=ref(__file__), specification=ref(SP))
save()
try:
    proof = json.loads(checked(SPEC['sensitivity_verification']).read_text())
    assert proof['status'] == 'verified' and proof['complete_hour_derivative_gate_passes']
    baseline = json.loads(checked(SPEC['baseline_verification']).read_text())
    assert baseline['status'] == 'verified' and baseline['temporal_gates']['passed'] and baseline['source_transfer_gates']['passed']
    parent = json.loads(checked(baseline['parent']).read_text())
    for item in SPEC['native_sources']: checked(item)
    for n in ('policy', 'primitive', 'simulation_helper'): checked(SPEC[n])
    original = read(parent['levels'][0]['initial'])
    functions(SPEC['carry_helper'], {'snapshot','restore'}, globals())
    functions(SPEC['allocation_helper'], {'allocation'}, globals())
    calibration=json.loads(checked(SPEC['oracle_verification']).read_text())
    assert calibration['status']=='verified' and calibration['oracle']==SPEC['oracle']
    checked(SPEC['oracle']);cal_spec=json.loads(checked(calibration['specification']).read_text())
    audit,_=build_auditor(cal_spec['physical_helper'],cal_spec['column_helper'],cal_spec['solver_helper'],cal_spec['eos'],check,checked)
    policy = install()
    report['policy'] = {k:v for k,v in policy.items() if not callable(v)}
    assert report['policy']['helper'] == SPEC['policy']
    for case in SPEC['trials']:
        count, delta = case['steps'], case['log_shear_change']
        dt = 3600/count
        model = simulation(dt_seconds=dt, energy_multiplier=SPEC['energy_multiplier'],
                           shear_amplitude=SPEC['shear_amplitude'], prandtl=1.)
        with model.state.settings.unlock():model.state.settings.alpha_tke=1.
        prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
        carry = prepared.pack(model.state)
        carry = restore(parent['levels'][0]['initial'],carry,parent['levels'][0]['carry_schema'])
        for n,v in carry.variables.items(): check(np.array_equal(np.asarray(v), original[n]), 'same initial '+n)
        carry = prepared.replace_variables(carry, u=carry.variables.u*jnp.exp(jnp.asarray(delta)))
        settings = dict(model.state.settings.items())
        for n,v in settings.items():
            if n not in ('dt_mom','dt_tracer','runlen'): assert v == parent['levels'][0]['settings'][n], n
        directory = OUT/case['label']
        directory.mkdir()
        initial, schema = snapshot(directory/'initial.npz', carry)
        assert len(read(initial)) == 145
        provenance = collect(dict(setup='native_wbank_finite_refinement_v1',device='cpu'), source_directory=directory/'sources')
        for key in ('runtime','versions','native_extensions','cpu_affinity'):
            assert provenance[key] == parent['levels'][0]['provenance'][key], key
        for name,digest in parent['levels'][0]['provenance']['source_sha256'].items(): assert ref(REPO/name)['sha256'] == digest, name
        level = dict(**case, dt_seconds=dt, initial=initial, carry_schema=schema, settings=settings, provenance=provenance)
        report['levels'].append(level)
        parameters, inputs = prepared.validate_parameters(None), prepared.validate_step_inputs(None)
        executable = prepared._compiled_step.lower(carry, parameters, inputs).compile()
        rows, last = [], initial
        journal = directory/'steps.jsonl'
        report['stage'] = case['label']
        with journal.open('x') as stream:
            for index in range(count):
                prepared.check_configuration()
                carry,_ = executable(carry, parameters, inputs)
                jax.block_until_ready(carry)
                prepared.check_status(carry)
                report['new_native_steps'] += 1
                assert report['new_native_steps'] <= SPEC['budget']['maximum_new_native_steps']
                endpoint, actual_schema = snapshot(directory/f'step-{index+1:04d}.npz', carry)
                assert actual_schema == schema
                a,b = read(last),read(endpoint)
                assert float(b['time']-a['time']) == dt and int(b['itt']) == index+1
                physical = audit(a,b,settings,SPEC['PE_recovery_bound_J'])
                row = dict(step=index+1,input=last,endpoint=endpoint,physical=physical)
                rows.append(row)
                stream.write(json.dumps(row,default=scalar)+'\n')
                stream.flush()
                last = endpoint
                if (index+1)%16 == 0: save()
        assert float(carry.variables.time) == 3600 and int(carry.variables.itt) == count
        level.update(journal=ref(journal), final=last, allocation=allocation(initial,last,rows,settings),
                     maximum_internal_cap_fraction=max(r['physical']['maximum_internal_cap_fraction'] for r in rows))
        save()
    assert report['new_native_steps'] == SPEC['budget']['maximum_new_native_steps']
    report.update(status='measured',stage='complete',decision='Ordinary transported-bank finite shear trajectories measured. Independent physical/refinement/prediction decisions are required; prior transient and all original failures retain their scope.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({k:report.get(k) for k in ('status','stage','new_native_steps','seconds','error')}),flush=True)
