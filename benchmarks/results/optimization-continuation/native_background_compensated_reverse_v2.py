"""Resume the fine adjoint using the saved coarse cotangent in the fine template."""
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
from veros.checkpointing import CheckpointedIntegrator,BinomialSchedule,validate_schedule

B=Path(__file__).resolve().parent
SP=B/'native-background-compensated-reverse-v2-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-background-compensated-reverse-v2-cpu';OUT.mkdir(exist_ok=False)
START=time.perf_counter()
report=dict(status='running',stage='resume-admission',checks=[],native_evaluations=0,AD_calls=0,control_VJP_calls=0,forward_states=[],snapshot_bytes=0,timing=dict(snapshot_seconds=0.))
source=Path(SPEC['helper']['path'])
assert hashlib.sha256(source.read_bytes()).hexdigest()==SPEC['helper']['sha256']
nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
report.update(producer=ref(__file__),specification=ref(SP));save()
try:
    checked(SPEC['producer'])
    prior=json.loads(checked(SPEC['prior']).read_text())
    prior_guard=json.loads(checked(SPEC['prior_guard']).read_text())
    check(prior['status']=='failed' and 'Terminal cotangent structure differs from the carry' in prior['error'] and prior_guard['returncode']==1,'retained interface failure after complete coarse segment')
    check(prior['coarse']['statistics']['reverse_steps']==21 and len(prior['preflight'])==4 and len(prior['forward_states'])==21 and all(c['passed'] for c in prior['checks']),'complete saved coarse result and recording probes')
    observer=json.loads(checked(SPEC['observer_verification']).read_text())
    check(observer['full_compensated_observers_admitted'] and observer['candidate_segmented_reverse_admitted'],'full finite response admission unchanged')
    forward=json.loads(checked(SPEC['forward_report']).read_text());native_proof=json.loads(checked(SPEC['native_verification']).read_text())
    for n in ('policy','primitive','simulation_helper','carry_helper','checkpoint_source'):checked(SPEC[n])
    for item in SPEC['native_sources']:checked(item)
    helper=checked(SPEC['carry_helper']);nodes=[n for n in ast.parse(helper.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'snapshot','restore'}]
    assert len(nodes)==2
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(helper),'exec'),globals())
    report['policy']={n:v for n,v in install().items() if not callable(v)}
    model=simulation(dt_seconds=SPEC['prefix_dt_seconds']);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    report.update(settings=forward['settings'],prefix_settings=dict(model.state.settings.items()),carry_schema=forward['carry_schema'],
        provenance=collect(dict(setup='native_background_compensated_reverse_v2',device='cpu'),source_directory=OUT/'sources'),
        coarse=prior['coarse'],preflight=prior['preflight'],forward_states=prior['forward_states'].copy(),reused_coarse=SPEC['prior'])
    check(report['prefix_settings']==forward['prefix_settings'],'same fine model settings')
    for name in ('runtime','versions','native_extensions','cpu_affinity'):
        check(report['provenance'][name]==forward['provenance'][name]==prior['provenance'][name],'compatible runtime '+name)
    initial=restore(forward['baseline']['initial'],prepared.pack(model.state),report['carry_schema'])
    def controlled(z):
        funds=SPEC['background_reference']*jnp.broadcast_to(jnp.r_[z,0.],initial.variables.research_background_energy.shape)*initial.variables.maskW
        return prepared.replace_variables(initial,research_background_energy=funds)
    before=controlled(jnp.ones(3));report['initial']=capture('checkpoint-initial',before)
    original,actual=read(forward['baseline']['initial']),read(report['initial'])
    check(original.keys()==actual.keys() and all(np.array_equal(original[n],actual[n]) for n in original),'exact150field initial replay')
    record=lambda records:records['physical_work_J'][0]/SPEC['physical_work_scale_J']
    driver=CheckpointedIntegrator(Recorded(prepared,SPEC['prefix_dt_seconds'],report['settings']['rho_0']),record_objective=record,reverse_compiler_options=SPEC['reverse']['compiler_options'])
    expected=jax.eval_shape(driver._terminal,before,{})[1][0]
    seed=jax.tree.map(lambda shape:np.zeros(shape.shape,dtype=shape.dtype),expected)
    saved=read(prior['coarse']['gradient'])
    floating=gradient_fields(seed)
    check(floating.keys()==saved.keys() and all(v.shape==saved[n].shape and v.dtype==saved[n].dtype for n,v in floating.items()),'identical complete floating cotangent schema across templates')
    variables=copy.copy(seed.variables)
    with variables.unlock():
        variables.update({n:jnp.asarray(saved[n]) for n in variables.fields() if n in saved})
    diagnostics={}
    for name,values in seed.diagnostics.items():
        replacement=copy.copy(values)
        with replacement.unlock():replacement.update({n:jnp.asarray(saved['diagnostic_'+name+'_'+n]) for n in values.fields() if 'diagnostic_'+name+'_'+n in saved})
        diagnostics[name]=replacement
    seed=seed._replace(variables=variables,diagnostics=diagnostics)
    check(jax.tree.structure(seed)==jax.tree.structure(expected),'fine template cotangent structure')
    transferred=gradient_fields(seed)
    check(transferred.keys()==saved.keys() and all(np.array_equal(np.asarray(v),saved[n]) for n,v in transferred.items()),'all saved coarse floating cotangents transferred exactly')
    report['terminal_seed']=arrays('fine-template-terminal-seed',**transferred)
    def observe(index,carry):
        step=index+1;actual=capture('checkpoint-forward-step-'+str(step),carry)
        a,b=read(actual),read(forward['baseline']['states'][step-1])
        check(a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a),'exact150field fine original-forward step'+str(step))
        report['forward_states'].append(dict(step=step,endpoint=actual));save()
    request('resumed-fine16step-cumulative-checkpoint',ad=True)
    reverse=driver.value_and_grad(before,n_steps=16,schedule=BinomialSchedule(16,ram_checkpoints=4),checkpoint_device=jax.devices('cpu')[0],observer=observe,terminal_cotangent=seed)
    fields=gradient_fields(reverse.gradient)
    _,pullback=jax.vjp(controlled,jnp.ones(3));gradient=np.asarray(pullback(reverse.gradient)[0]);report['control_VJP_calls']=1
    report['fine']=dict(endpoint=capture('fine-checkpoint-endpoint',reverse.final),gradient=arrays('initial-complete-carry-gradient',**fields),value=float(reverse.value),statistics=reverse.statistics)
    value=float(reverse.value)+prior['coarse']['value'];report['products']=arrays('checkpoint-funding-gradient',gradient=gradient,value=value)
    check(all(np.isfinite(np.asarray(v)).all() for v in fields.values()),'all floating initial cotangents finite')
    check(len(report['forward_states'])==37 and sorted(v['step'] for v in report['forward_states'])==list(range(1,38)),'complete37step original-forward replay with saved coarse segment')
    stats=reverse.statistics;expected_counts=validate_schedule(BinomialSchedule(16,ram_checkpoints=4))
    check(all(stats[k]==v for k,v in expected_counts.items()) and stats['peak_ram_checkpoints']==4 and stats['disk_saves']==0,'frozen fine schedule')
    target=np.array(native_proof['cumulative_allocation_Jacobian_per_initial_physical_bank'])[5]*SPEC['initial_physical_energy_J']/SPEC['physical_work_scale_J']
    baseline_value=float(native_proof['baseline_physical_work_decimal'])/SPEC['physical_work_scale_J']
    check(np.isclose(value,baseline_value,rtol=1e-12,atol=1e-8),'complete cumulative physical-work value')
    check(np.allclose(gradient,target,rtol=SPEC['criteria']['transpose_rtol'],atol=SPEC['criteria']['transpose_atol']),'complete37step cumulative funding transpose',dict(actual=gradient.tolist(),forward=target.tolist()))
    report.update(status='measured',stage='complete',composed_gradient=gradient.tolist(),forward_target=target.tolist(),objective_value=value,
        scope='Resume only16fine checkpoint steps; reuse completed21coarse adjoint after exact fieldwise transfer to fine cotangent template. No core change, omitted floating leaf or repeated coarse integration. Original ordinary-native failure retained.',
        decision='Independent seed-transfer, full37state replay, direct physical-work products and analytic control pullback required.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_evaluations','AD_calls','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
