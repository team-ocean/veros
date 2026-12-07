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
variant=f'constant-prandtl-{steps}-gpu'
changes=dict(enable_Prandtl_tke=False)
config = dict(setup='global_4deg',physics='default',mode='study',steps=steps,spinup_steps=360,neutral_policy='nonstable',ram_checkpoints=16,disk_checkpoints=0,device='gpu')
root=Path('benchmarks/results/optimization-m1/derivative-path')
path=root/f'long-ablation-{variant}.json'
start=time.perf_counter()
report=dict(status='running',config=config,changes=changes,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=str(root/'constant-prandtl-long-probe.py'),probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),measurements=[])
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save()
original=GlobalFourDegreeSetup.__init__
def initialize(self,*args,override=None,**kwargs):
 override=dict(override or {});override.update(changes);return original(self,*args,override=override,**kwargs)
GlobalFourDegreeSetup.__init__=initialize
report['physical_variant']=dict(changes=changes,scope='Use the existing constant turbulent Prandtl-number option with its unchanged configured coefficient; all turbulent-energy and tracer processes remain enabled.')
from veros import veros_kernel,KernelOutput
from veros.core import tke
from veros.core.operators import numpy as npx,update,at
native_tke=tke.integrate_tke_kernel
@veros_kernel
def projected_tke(state):
 out=native_tke(state);values=out.tke[...,state.variables.taup1]
 threshold=64*npx.finfo(values.dtype).eps*npx.max(npx.abs(values),axis=-1)
 surface=npx.where(npx.abs(values[...,-1])<=threshold,0,values[...,-1])
 return KernelOutput(**dict(out._asdict(),tke=update(out.tke,at[:,:,-1,state.variables.taup1],surface)))
tke.integrate_tke_kernel=projected_tke
report['numerical_policy']=dict(surface_relative_roundoff_threshold=64*np.finfo(np.float64).eps,prandtl_law='existing constant option',energy_floor=False)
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
report.update(response_settings=dict(ocean.sim.state.settings.items()),preparation='360 days of preparation with the existing constant Prandtl option and recorded surface roundoff projection; remaining native physical settings and flux formulas are unchanged.',initial_state_comparison=comparison,prepared_surface_nonzero_roundoff_count=int(np.count_nonzero(small_surface)),baseline_prepared_snapshot=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()))
save()
response=Response(ocean,(2,3,6,7),altered);provider=response.finite_provider();provider.activate('tangent')
point=jnp.zeros(4);direction=jnp.arange(1,5,dtype=point.dtype);direction/=jnp.linalg.norm(direction)
_,(dc,dp)=jax.jvp(lambda z:provider.controls(z,0,0),(point,),(direction,))
base,p=provider.controls(point,0,0)
epsilons=(1e-5,3e-6,1e-6,3e-7,1e-7)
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
area=float(jnp.sum(ocean.area));report['forcing_budgets']=[]
for label,c in [('base',base)]+[(f'plus-{i}',plus) for i,(_,plus,pp,minus,pm) in enumerate(pairs)]+[(f'minus-{i}',minus) for i,(_,plus,pp,minus,pm) in enumerate(pairs)]:
 report['forcing_budgets'].append(dict(case=label,**{name:float(getattr(c.variables,'research_'+name+'_input')/(scale*area*steps*ocean.dt)) for name,scale in [('heat',20),('salt',3.5e-6)]}))
report['terminal_positive_salinity']=bool(jnp.all(base.variables.salt>=0))
report['terminal_prandtl_bounds']=[float(jnp.min(base.variables.Prandtlnumber)),float(jnp.max(base.variables.Prandtlnumber))]
report['terminal_field_comparison']={}
with np.load(root/'native-gpu-state-3600-base.npz') as data:
 for name in ('temp','salt','tke','u','v'):
  x=np.asarray(getattr(base.variables,name));y=data[name]
  report['terminal_field_comparison'][name]=dict(max_error=float(np.max(np.abs(x-y))),relative_l2_error=float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-30)))
report['status']='completed';save()
