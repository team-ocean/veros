"""Locate early native TKE secant error with daily transport decomposition."""

from pathlib import Path
import hashlib,time
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

root=Path(__file__).parent/'consistent-tke-field-frontier'
root.mkdir(exist_ok=True)
path=root/'products.json'
assert not path.exists()
config=dict(setup='global_4deg',physics='default',mode='study',steps=120,spinup_steps=0,
            neutral_policy='nonstable',ram_checkpoints=16,disk_checkpoints=0,device='cpu')
snapshot=Path('benchmarks/results/optimization-m1/derivative-path/native-prepared-initial.npz')
started=time.perf_counter()
report=dict(status='running',config=config,adopted=False,physics_parent={'path': '/home/dion/codes/veros/benchmarks/results/optimization-continuation/consistent-tke-full-step/result.json', 'sha256': '42dfb64c47ed0fb93ab71c16ca07c3611288643d6363bde8138d389d08e8ddb6'},provenance=collect(config,source_directory=root/'sources'),
            probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            initial_snapshot=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()),
            measurements=[],snapshots=[],
            stopping_rule='First day when the 1e-5 TKE field secant has relative tangent error above 0.1, or day 120. This is a diagnostic trigger, not a scientific acceptance gate.',
            scope='Daily early-field error decomposition on the native CPU trajectory, restoring the historical 360-day prepared carry. Frozen experimental continuous-allocation/damping model; not adopted. Historical native prepared initial carry is retained. No full-ten-year or new-model spinup acceptance.')

def save():
    report['seconds']=time.perf_counter()-started
    write_result(path,report)

save()
ocean=ResearchOcean(config,CASES['perturbation_trajectory'])
with np.load(snapshot) as data:
    fields=set(data.files)-{'failure_code','failed_iteration'}
    assert fields==set(ocean.initial.variables.fields())
    ocean.initial=ocean.prepared.replace_variables(ocean.initial,**{n:jnp.asarray(data[n]) for n in fields})
    ocean.initial=ocean.initial._replace(failure_code=jnp.asarray(data['failure_code']),failed_iteration=jnp.asarray(data['failed_iteration']))
provider=Response(ocean,(2,3,6,7),config).finite_provider()
provider.activate('tangent')
point=jnp.zeros(4)
direction=jnp.arange(1,5,dtype=point.dtype)
direction/=jnp.linalg.norm(direction)
base,parameters=provider.controls(point,0,0)
_,(dc,dp)=jax.jvp(lambda z:provider.controls(z,0,0),(point,),(direction,))
pairs=[(eps,*provider.controls(point+eps*direction,0,0),*provider.controls(point-eps*direction,0,0)) for eps in (1e-5,3e-6,1e-6)]
for step in range(1,121):
    _,next_dc=provider.tangent_step(base,parameters,dc,dp)
    next_base,_=ocean.prepared.step(base,parameters=parameters)
    row=dict(step=step,pairs=[])
    updated=[]
    for eps,plus,pp,minus,pm in pairs:
        def secant(a,b):
            if jnp.issubdtype(a.dtype,jnp.inexact):return (a-b)/(2*eps)
            assert np.array_equal(a,b)
            return np.zeros(a.shape,dtype=jax.dtypes.float0)
        incoming=jax.tree.map(secant,plus,minus)
        input_secant=jax.tree.map(secant,pp,pm)
        _,transport=provider.tangent_step(base,parameters,incoming,input_secant)
        next_plus,_=ocean.prepared.step(plus,parameters=pp)
        next_minus,_=ocean.prepared.step(minus,parameters=pm)
        for carry in (next_base,next_plus,next_minus):ocean.prepared.check_status(carry)
        sample=dict(epsilon=eps,fields={})
        for name,mask in [('temp','maskT'),('salt','maskT'),('tke','maskW')]:
            wet=np.asarray(getattr(next_base.variables,mask)[2:-2,2:-2])>0
            a=np.asarray(getattr(next_dc.variables,name)[2:-2,2:-2,:,next_base.variables.tau])[wet]
            t=np.asarray(getattr(transport.variables,name)[2:-2,2:-2,:,next_base.variables.tau])[wet]
            f=np.asarray((getattr(next_plus.variables,name)[2:-2,2:-2,:,next_plus.variables.tau]-getattr(next_minus.variables,name)[2:-2,2:-2,:,next_minus.variables.tau])/(2*eps))[wet]
            sample['fields'][name]=dict(ad_norm=float(np.linalg.norm(a)),secant_norm=float(np.linalg.norm(f)),
                                        relative_error=float(np.linalg.norm(f-a)/max(np.linalg.norm(a),1e-30)),
                                        local_defect_norm=float(np.linalg.norm(f-t)),
                                        transported_incoming_error_norm=float(np.linalg.norm(t-a)))
        wet=np.asarray(base.variables.maskW[2:-2,2:-2])>0
        p=plus.variables.tke[2:-2,2:-2,:,plus.variables.tau]
        m=minus.variables.tke[2:-2,2:-2,:,minus.variables.tau]
        sample['incoming_tke_positivity_crossings']=int(np.sum(np.asarray((p>0)!=(m>0))&wet))
        row['pairs'].append(sample)
        updated.append((eps,next_plus,pp,next_minus,pm))
    report['measurements'].append(row)
    save()
    if row['pairs'][0]['fields']['tke']['relative_error']>.1:
        report['trigger_day']=step
        for day,c,p,t,label in [(step-1,base,parameters,dc,'base'),(step,next_base,parameters,next_dc,'base'),
                                (step-1,pairs[0][1],pairs[0][2],None,'plus'),(step,updated[0][1],updated[0][2],None,'plus'),
                                (step-1,pairs[0][3],pairs[0][4],None,'minus'),(step,updated[0][3],updated[0][4],None,'minus')]:
            target=root/f'state-{day}-{label}.npz'
            arrays={n:np.asarray(v) for n,v in c.variables.items()}
            arrays.update(failure_code=np.asarray(c.failure_code),failed_iteration=np.asarray(c.failed_iteration))
            arrays.update({f'parameter_{n}':np.asarray(v) for n,v in p.items() if v is not None})
            if t is not None:arrays.update({f'tangent_{n}':np.asarray(v) for n,v in t.variables.items() if v.dtype!=jax.dtypes.float0})
            np.savez_compressed(target,**arrays)
            report['snapshots'].append(dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
            save()
        break
    base,dc,pairs=next_base,next_dc,updated
report['status']='measured'
save()

if 'trigger_day' not in report:
    report['endpoint_snapshots']=[]
    cases=[('base',base,parameters,dc)]
    for index,(_,plus,pp,minus,pm) in enumerate(pairs):
        cases.extend(((f'plus-{index}',plus,pp,None),(f'minus-{index}',minus,pm,None)))
    for label,carry,params,derivative in cases:
        target=root/f'endpoint-120-{label}.npz'
        assert not target.exists()
        arrays={name:np.asarray(value) for name,value in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code),failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update({'parameter_'+name:np.asarray(value) for name,value in params.items() if value is not None})
        if derivative is not None:
            arrays.update({'tangent_'+name:np.asarray(value) for name,value in derivative.variables.items() if value.dtype!=jax.dtypes.float0})
        np.savez_compressed(target,**arrays)
        report['endpoint_snapshots'].append(dict(step=120,case=label,path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        save()
    report['endpoint_restart_available']=True
    save()
