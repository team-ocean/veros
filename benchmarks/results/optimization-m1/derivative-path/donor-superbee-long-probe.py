from pathlib import Path
import sys, time, hashlib, gc, ctypes
from benchmarks.ad_demos.baseline import configure
configure("gpu")
import jax, jax.numpy as jnp, numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from veros.setups.global_4deg import GlobalFourDegreeSetup
steps=int(sys.argv[1])
variant=f'donor-superbee-{steps}-gpu'
changes = {}
config = dict(setup='global_4deg',physics='default',mode='study',steps=steps,spinup_steps=360,neutral_policy='nonstable',ram_checkpoints=16,disk_checkpoints=0,device='gpu')
root=Path('benchmarks/results/optimization-m1/derivative-path')
path=root/f'long-ablation-{variant}.json'
start=time.perf_counter()
report=dict(status='running',config=config,changes=changes,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=str(root/'donor-superbee-long-probe.py'),probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),measurements=[])
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save()
import inspect
from veros.core import advection
original_helper=inspect.getsource(advection._adv_superbee.function)
old_return='return vel[s] * (var[sp1] + var[s]) * 0.5 - npx.abs(vel[s]) * ((1.0 - cr) + uCFL * cr) * rj * 0.5'
new_return='center = vel[s] * (var[sp1] + var[s]) * 0.5\n    donor = npx.where(vel[s] >= 0, var[s], var[sp1])\n    low_order = (1 - mask[s]) * center + mask[s] * vel[s] * donor\n    return low_order + npx.abs(vel[s]) * (1 - uCFL) * cr * rj * 0.5'
assert old_return in original_helper
patched_helper=original_helper.replace(old_return,new_return)
namespace=dict(advection.__dict__)
exec(compile(patched_helper,'<donor-superbee-probe>','exec'),namespace)
advection._adv_superbee=namespace['_adv_superbee']
helper_path=root/'donor-superbee-helper.py';helper_path.write_text(patched_helper)
report['arithmetic_variant']=dict(scope='Superbee flux evaluated as masked upwind flux plus limiter correction; the mathematical formula and physical settings are unchanged.',source_snapshot=str(helper_path),source_sha256=hashlib.sha256(helper_path.read_bytes()).hexdigest())
altered=dict(config)
ocean=ResearchOcean(altered,CASES['perturbation_trajectory'])
snapshot=root/'native-prepared-initial.npz'
comparison={}
with np.load(snapshot) as data:
 for name in ('temp','salt','tke','u','v'):
  x=np.asarray(getattr(ocean.initial.variables,name));y=data[name]
  comparison[name]=dict(max_error=float(np.max(np.abs(x-y))),relative_l2_error=float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-30)))
values=np.asarray(ocean.initial.variables.tke)[2:-2,2:-2]
threshold=64*np.finfo(values.dtype).eps*np.max(np.abs(values),axis=2)
small_surface=(np.abs(values[:,:,-1,:])<=threshold)&(values[:,:,-1,:]!=0)
report.update(response_settings=dict(ocean.sim.state.settings.items()),preparation='360 days of fixed native preparation using the donor-form Superbee arithmetic; no energy projection.',initial_state_comparison=comparison,prepared_surface_nonzero_roundoff_count=int(np.count_nonzero(small_surface)),baseline_prepared_snapshot=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()))
save()
response=Response(ocean,(2,3,6,7),altered);provider=response.finite_provider();provider.activate('tangent')
point=jnp.zeros(4);direction=jnp.arange(1,5,dtype=point.dtype);direction/=jnp.linalg.norm(direction)
_,(dc,dp)=jax.jvp(lambda z:provider.controls(z,0,0),(point,),(direction,))
base,p=provider.controls(point,0,0)
epsilons=(1e-5,3e-6,1e-6,3e-7)
pairs=[(epsilon,*provider.controls(point+epsilon*direction,0,0),*provider.controls(point-epsilon*direction,0,0)) for epsilon in epsilons]
for step in range(1,steps+1):
 _,dc=provider.tangent_step(base,p,dc,dp);base,_=ocean.prepared.step(base,parameters=p)
 updated=[]
 for epsilon,plus,pp,minus,pm in pairs:
  plus,_=ocean.prepared.step(plus,parameters=pp);minus,_=ocean.prepared.step(minus,parameters=pm);updated.append((epsilon,plus,pp,minus,pm))
 pairs=updated
 if step not in (1,2,3,4,5,6,7,30,90) and step%120:continue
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
rows=[r for r in report['measurements'] if r['step'] in ((1200,2400,3600) if steps==3600 else (steps,))]
ad=float(np.mean([r['heat_jvp'] for r in rows]));fds=[float(np.mean([r['finite_differences'][i]['heat'] for r in rows])) for i in range(len(epsilons))]
report['mean_heat_products']=dict(jvp=ad,finite_differences=[dict(epsilon=e,value=f,passed=bool(np.isclose(f,ad,rtol=2e-3,atol=1e-8))) for e,f in zip(epsilons,fds)])
terminal=report['measurements'][-1]
report['terminal_products']={}
for feature in ('heat','amoc'):
 ad=terminal[f'{feature}_jvp']
 report['terminal_products'][feature]=dict(jvp=ad,finite_differences=[dict(epsilon=r['epsilon'],value=r[feature],passed=bool(np.isclose(r[feature],ad,rtol=2e-3,atol=1e-8))) for r in terminal['finite_differences']])
report['status']='completed';save()
