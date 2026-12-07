from pathlib import Path
import sys, time, hashlib, gc, ctypes
from benchmarks.ad_demos.baseline import configure
configure("cpu")
import jax, jax.numpy as jnp, numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
variant = 'surface-constraint-annual'
changes = {}
config = dict(setup='global_4deg',physics='default',mode='study',steps=360,spinup_steps=360,neutral_policy='nonstable',ram_checkpoints=16,disk_checkpoints=0,device='cpu')
root=Path('/home/dion/codes/veros/benchmarks/results/optimization-continuation/tke-surface-constraint-annual')
path=root/'result.json'
start=time.perf_counter()
report=dict(status='running',config=config,physics_parent={'path': '/home/dion/codes/veros/benchmarks/results/optimization-continuation/tke-surface-constraint-frontier/products.json', 'sha256': '5de33da568556b8c7a9530e27411b3e46f60822d6c391263e604f4c169d80005'},adopted=False,scope='One-year frozen experimental physics diagnostic; not ten-year acceptance. Stop at day 120/240 if fewer than two original-tolerance scalar finite differences match.',changes=changes,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=str(Path(__file__).resolve()),probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),measurements=[])
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save()
altered=dict(config,spinup_steps=0)
ocean=ResearchOcean(altered,CASES['perturbation_trajectory'])
snapshot=Path('benchmarks/results/optimization-m1/derivative-path/native-prepared-initial.npz')
with np.load(snapshot) as data:
 fields=set(data.files)-{'failure_code','failed_iteration'}
 assert set(ocean.initial.variables.fields())==fields
 initial=ocean.prepared.replace_variables(ocean.initial,**{name:jnp.asarray(data[name]) for name in fields})
 initial=initial._replace(failure_code=jnp.asarray(data['failure_code']),failed_iteration=jnp.asarray(data['failed_iteration']))
ocean.initial=initial
report.update(response_settings=dict(ocean.sim.state.settings.items()),preparation='Native 360-day prepared carry restored from the complete saved state for the frozen experimental CPU surface-constraint response.',native_prepared_initial_snapshot=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()))
response=Response(ocean,(2,3,6,7),altered);provider=response.finite_provider();provider.activate('tangent')
point=jnp.zeros(4);direction=jnp.arange(1,5,dtype=point.dtype);direction/=jnp.linalg.norm(direction)
_,(dc,dp)=jax.jvp(lambda z:provider.controls(z,0,0),(point,),(direction,))
base,p=provider.controls(point,0,0)
epsilons=(1e-5,3e-6,1e-6)
pairs=[(epsilon,*provider.controls(point+epsilon*direction,0,0),*provider.controls(point-epsilon*direction,0,0)) for epsilon in epsilons]
for step in range(1,361):
 _,dc=provider.tangent_step(base,p,dc,dp);base,_=ocean.prepared.step(base,parameters=p)
 updated=[]
 for epsilon,plus,pp,minus,pm in pairs:
  plus,_=ocean.prepared.step(plus,parameters=pp);minus,_=ocean.prepared.step(minus,parameters=pm);updated.append((epsilon,plus,pp,minus,pm))
 pairs=updated
 if step in (120,240,360):
  cases=[('base',base,p)]+[(f'plus-{i}',plus,pp) for i,(_,plus,pp,minus,pm) in enumerate(pairs)]+[(f'minus-{i}',minus,pm) for i,(_,plus,pp,minus,pm) in enumerate(pairs)]
  for label,carry,parameters in cases:
   target=root/f'{variant}-state-{step}-{label}.npz'
   arrays={name:np.asarray(getattr(carry.variables,name)) for name in carry.variables.fields()}
   arrays.update(failure_code=np.asarray(carry.failure_code),failed_iteration=np.asarray(carry.failed_iteration))
   arrays.update({f'parameter_{name}':np.asarray(value) for name,value in parameters.items() if value is not None})
   if label=='base':arrays.update({f'tangent_{name}':np.asarray(getattr(dc.variables,name)) for name in dc.variables.fields() if getattr(dc.variables,name).dtype!=jax.dtypes.float0})
   np.savez_compressed(target,**arrays)
   report.setdefault('state_snapshots',[]).append(dict(step=step,case=label,path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),complete_primal_variables=True,complete_parameters=True))
 if step not in (1,7,30,90) and step%120:continue
 value,jvp=jax.jvp(ocean.observe,(base,),(dc,));row=dict(step=step,heat_value=float(value[ocean.heat_index]),heat_jvp=float(jvp[ocean.heat_index]),amoc_value=float(value[ocean.amoc_index]),amoc_jvp=float(jvp[ocean.amoc_index]),finite_differences=[])
 for epsilon,plus,pp,minus,pm in pairs:
  for carry in (base,plus,minus):ocean.prepared.check_status(carry)
  fd=(ocean.observe(plus)-ocean.observe(minus))/(2*epsilon)
  result=dict(epsilon=epsilon,heat=float(fd[ocean.heat_index]),amoc=float(fd[ocean.amoc_index]),fields={})
  for name,mask in [('temp','maskT'),('salt','maskT'),('tke','maskW')]:
   wet=np.asarray(getattr(base.variables,mask)[2:-2,2:-2])>0
   a=np.asarray(getattr(dc.variables,name)[2:-2,2:-2,:,base.variables.tau])[wet]
   f=np.asarray((getattr(plus.variables,name)[2:-2,2:-2,:,plus.variables.tau]-getattr(minus.variables,name)[2:-2,2:-2,:,minus.variables.tau])/(2*epsilon))[wet]
   result['fields'][name]=dict(jvp_norm=float(np.linalg.norm(a)),fd_error_norm=float(np.linalg.norm(f-a)),relative_error=float(np.linalg.norm(f-a)/max(np.linalg.norm(a),1e-30)))
  row['finite_differences'].append(result)
 report['measurements'].append(row);save();print(variant,step,row['heat_jvp'],[r['heat'] for r in row['finite_differences']],flush=True)
 if step in (120,240):
  matched={name:sum(bool(np.isclose(r[name],row[name+'_jvp'],rtol=2e-3,atol=1e-8)) for r in row['finite_differences']) for name in ('heat','amoc')}
  if min(matched.values())<2:
   report.update(status='stopped_derivative_gate',stop_day=step,matching_finite_differences=matched);save();raise SystemExit(0)

rows=[r for r in report['measurements'] if r['step'] in (120,240,360)]
ad=float(np.mean([r['heat_jvp'] for r in rows]));fds=[float(np.mean([r['finite_differences'][i]['heat'] for r in rows])) for i in range(len(epsilons))]
report['mean_heat_products']=dict(jvp=ad,finite_differences=[dict(epsilon=e,value=f,passed=bool(np.isclose(f,ad,rtol=2e-3,atol=1e-8))) for e,f in zip(epsilons,fds)])
terminal=report['measurements'][-1]
report['terminal_products']={}
for feature in ('heat','amoc'):
 ad=terminal[f'{feature}_jvp']
 report['terminal_products'][feature]=dict(jvp=ad,finite_differences=[dict(epsilon=r['epsilon'],value=r[feature],passed=bool(np.isclose(r[feature],ad,rtol=2e-3,atol=1e-8))) for r in terminal['finite_differences']])
report['status']='completed';save()
