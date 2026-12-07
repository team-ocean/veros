"""Two-segment native checkpoint adjoint of cumulative physical mixing work."""
import ast
import copy
import zipfile
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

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
SP=B/'native-background-compensated-reverse-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-background-compensated-reverse-v1-cpu';OUT.mkdir(exist_ok=False)
START=time.perf_counter()
report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,control_VJP_calls=0,forward_states=[],snapshot_bytes=0,timing=dict(snapshot_seconds=0.))


def ref(p):
    p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')


def check(value,name,detail=None):
    report['checks'].append(dict(name=name,passed=bool(value),detail=detail));save();assert bool(value),name


def request(label,ad=False):
    report['stage']=label;report['native_evaluations']+=1;report['AD_calls']+=int(ad)
    assert report['native_evaluations']<=SPEC['budget']['native_evaluations'] and report['AD_calls']<=SPEC['budget']['AD_calls'];save()


def capture(label,carry):
    item,schema=snapshot(OUT/(label+'.npz'),carry);assert schema==report['carry_schema']
    assert sum(p.stat().st_size for p in OUT.glob('*.npz'))<=SPEC['budget']['maximum_saved_bytes']
    return item


def arrays(label,**values):
    p=OUT/(label+'.npz');assert not p.exists()
    np.savez_compressed(p,**{n:np.asarray(v) for n,v in values.items()});return ref(p)


def gradient_fields(carry):
    fields={n:v for n,v in carry.variables.items() if np.issubdtype(v.dtype,np.floating)}
    for name,values in carry.diagnostics.items():
        fields.update({'diagnostic_'+name+'_'+n:v for n,v in values.items() if np.issubdtype(v.dtype,np.floating)})
    return fields


class Recorded:
    def __init__(self,prepared,dt,rho):
        self.prepared=prepared;self.dt=dt;self.rho=rho

    def __getattr__(self,name):
        return getattr(self.prepared,name)

    def step(self,carry,**overrides):
        endpoint,_=self.prepared.step(carry,**overrides)
        vs=endpoint.variables;r=(slice(2,4),slice(2,4))
        mid=.5*(vs.Nsqr[r][:,:,:,vs.taum1]+vs.Nsqr[r][:,:,:,vs.tau])
        width=vs.dzw.at[-1].multiply(.5)
        work=self.dt*self.rho*jnp.sum(vs.kappaM[r][...,:3]*mid[...,:3]*vs.area_t[r][...,None]*width[:3])
        return endpoint,dict(physical_work_J=work)


report.update(producer=ref(__file__),specification=ref(SP));save()
try:
    checked(SPEC['producer'])
    observer=json.loads(checked(SPEC['observer_verification']).read_text())
    check(observer['full_compensated_observers_admitted'] and observer['candidate_segmented_reverse_admitted'],'independently admitted compensated full-observer candidate')
    forward=json.loads(checked(SPEC['forward_report']).read_text())
    native_proof=json.loads(checked(SPEC['native_verification']).read_text())
    check(native_proof['candidate_forward_products_admitted'] and not native_proof['candidate_positive_Taylor_gate_passed'],'retain native forward and original Taylor scopes')
    for n in ('policy','primitive','simulation_helper','carry_helper','checkpoint_source'):checked(SPEC[n])
    for item in SPEC['native_sources']:checked(item)
    helper=checked(SPEC['carry_helper']);nodes=[n for n in ast.parse(helper.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'snapshot','restore'}]
    assert len(nodes)==2
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(helper),'exec'),globals())
    report['policy']={n:v for n,v in install().items() if not callable(v)}
    coarse=simulation(dt_seconds=SPEC['dt_seconds']);cp=coarse.prepare_integrator(record_diagnostics=(),checkpoint=True)
    fine=simulation(dt_seconds=SPEC['prefix_dt_seconds']);fp=fine.prepare_integrator(record_diagnostics=(),checkpoint=True)
    report.update(settings=dict(coarse.state.settings.items()),prefix_settings=dict(fine.state.settings.items()),
        carry_schema=forward['carry_schema'],provenance=collect(dict(setup='native_background_compensated_reverse_v1',device='cpu'),source_directory=OUT/'sources'))
    check(report['settings']==forward['settings'] and report['prefix_settings']==forward['prefix_settings'],'exact frozen two-timestep settings')
    for name in ('runtime','versions','native_extensions','cpu_affinity'):
        check(report['provenance'][name]==forward['provenance'][name],'compatible runtime '+name)
    initial=restore(forward['baseline']['initial'],fp.pack(fine.state),report['carry_schema'])
    middle=restore(forward['baseline']['states'][15],cp.pack(coarse.state),report['carry_schema'])
    def controlled(z):
        funds=SPEC['background_reference']*jnp.broadcast_to(jnp.r_[z,0.],initial.variables.research_background_energy.shape)*initial.variables.maskW
        return fp.replace_variables(initial,research_background_energy=funds)
    before=controlled(jnp.ones(3))
    record=lambda records:records['physical_work_J'][0]/SPEC['physical_work_scale_J']
    fine_driver=CheckpointedIntegrator(Recorded(fp,SPEC['prefix_dt_seconds'],report['settings']['rho_0']),record_objective=record,reverse_compiler_options=SPEC['reverse']['compiler_options'])
    coarse_driver=CheckpointedIntegrator(Recorded(cp,SPEC['dt_seconds'],report['settings']['rho_0']),record_objective=record,reverse_compiler_options=SPEC['reverse']['compiler_options'])
    report['initial']=capture('checkpoint-initial',before)
    restored_initial,frozen_initial=read(report['initial']),read(forward['baseline']['initial'])
    check(restored_initial.keys()==frozen_initial.keys() and all(np.array_equal(v,frozen_initial[n]) for n,v in restored_initial.items()),'exact controlled native initial')
    # Original forward kernels with recording must preserve every carried field.
    report['preflight']=[]
    for step in SPEC['preflight_steps']:
        item=forward['baseline']['initial'] if step==0 else forward['baseline']['states'][step-1]
        prepared,model,driver=(fp,fine,fine_driver) if step<16 else (cp,coarse,coarse_driver)
        carry=restore(item,prepared.pack(model.state),report['carry_schema'])
        request('recording-preflight-'+str(step+1))
        endpoint,value=driver._forward(carry,{},{});prepared.check_status(endpoint)
        actual=capture('preflight-step-'+str(step+1),endpoint);a,b=read(actual),read(forward['baseline']['states'][step])
        check(a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a),'exact150field recording preflight step'+str(step+1))
        report['preflight'].append(dict(step=step+1,endpoint=actual,contribution=float(value)))
    def observe(offset):
        def callback(index,carry):
            step=offset+index+1
            actual=capture('checkpoint-forward-step-'+str(step),carry)
            a,b=read(actual),read(forward['baseline']['states'][step-1])
            check(a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a),'exact150field checkpoint original-forward step'+str(step))
            report['forward_states'].append(dict(step=step,endpoint=actual));save()
        return callback
    request('coarse21step-cumulative-checkpoint',ad=True)
    coarse_reverse=coarse_driver.value_and_grad(middle,n_steps=21,schedule=BinomialSchedule(21,ram_checkpoints=4),checkpoint_device=jax.devices('cpu')[0],observer=observe(16))
    coarse_fields=gradient_fields(coarse_reverse.gradient)
    report['coarse']=dict(endpoint=capture('coarse-checkpoint-endpoint',coarse_reverse.final),
        gradient=arrays('coarse-complete-carry-gradient',**coarse_fields),value=float(coarse_reverse.value),statistics=coarse_reverse.statistics)
    save()
    request('fine16step-cumulative-checkpoint',ad=True)
    fine_reverse=fine_driver.value_and_grad(before,n_steps=16,schedule=BinomialSchedule(16,ram_checkpoints=4),checkpoint_device=jax.devices('cpu')[0],observer=observe(0),terminal_cotangent=coarse_reverse.gradient)
    fields=gradient_fields(fine_reverse.gradient)
    _,pullback=jax.vjp(controlled,jnp.ones(3));gradient=np.asarray(pullback(fine_reverse.gradient)[0]);report['control_VJP_calls']=1
    report['fine']=dict(endpoint=capture('fine-checkpoint-endpoint',fine_reverse.final),
        gradient=arrays('initial-complete-carry-gradient',**fields),value=float(fine_reverse.value),statistics=fine_reverse.statistics)
    value=float(coarse_reverse.value+fine_reverse.value)
    report['products']=arrays('checkpoint-funding-gradient',gradient=gradient,value=value)
    check(all(np.isfinite(np.asarray(v)).all() for v in fields.values()) and all(np.isfinite(np.asarray(v)).all() for v in coarse_fields.values()),'all floating segment carry cotangents finite')
    check(len(report['forward_states'])==37 and sorted(v['step'] for v in report['forward_states'])==list(range(1,38)),'complete37step original-forward replay')
    for name,count in [('coarse',21),('fine',16)]:
        stats=report[name]['statistics'];expected=validate_schedule(BinomialSchedule(count,ram_checkpoints=4))
        check(all(stats[k]==v for k,v in expected.items()) and stats['peak_ram_checkpoints']==4 and stats['disk_saves']==0,'frozen '+name+' checkpoint schedule')
    target=np.array(native_proof['cumulative_allocation_Jacobian_per_initial_physical_bank'])[5]*SPEC['initial_physical_energy_J']/SPEC['physical_work_scale_J']
    baseline_value=float(native_proof['baseline_physical_work_decimal'])/SPEC['physical_work_scale_J']
    check(np.isclose(value,baseline_value,rtol=1e-12,atol=1e-8),'complete cumulative physical-work value')
    check(np.allclose(gradient,target,rtol=SPEC['criteria']['transpose_rtol'],atol=SPEC['criteria']['transpose_atol']),'complete37step cumulative funding transpose',dict(actual=gradient.tolist(),forward=target.tolist()))
    report.update(status='measured',stage='complete',composed_gradient=gradient.tolist(),forward_target=target.tolist(),objective_value=value,
        scope='Native complete-carry37step cumulative physical-work adjoint composed at step16 with prescribed terminal cotangent. Revised compensated finite-response observer admission; ordinary-native Taylor failure retained.',
        decision='Independent analytic control pullback, direct physical-work product reconstruction and all37step replay required before admission.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_evaluations','AD_calls','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
