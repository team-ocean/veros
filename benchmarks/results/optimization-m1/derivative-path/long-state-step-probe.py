from pathlib import Path
import hashlib,time
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax,jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
root=Path('benchmarks/results/optimization-m1/derivative-path');path=root/'long-state-step.json'
config=dict(setup='global_4deg',physics='default',mode='study',steps=1,spinup_steps=0,neutral_policy='nonstable',ram_checkpoints=16,disk_checkpoints=0,device='gpu')
start=time.perf_counter();report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),measurements=[])
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save()
ocean=ResearchOcean(config,CASES['perturbation_trajectory']);response=Response(ocean,(2,3,6,7),config);provider=response.finite_provider();provider.activate('tangent')
point=jnp.zeros(4);direction=jnp.arange(1,5,dtype=point.dtype);direction/=jnp.linalg.norm(direction)
template,parameters=provider.controls(point,0,0)
_,(zero,dp)=jax.jvp(lambda z:provider.controls(z,0,0),(point,),(direction,))
def shifted(x,dx,e):
 return x+e*dx if jnp.issubdtype(x.dtype,jnp.inexact) else x
for step in (1200,2400,3600):
 source=root/f'native-gpu-state-{step}-base.npz'
 with np.load(source) as data:
  fields={n:jnp.asarray(data[n]) for n in template.variables.fields()}
  carry=ocean.prepared.replace_variables(template,**fields)._replace(failure_code=jnp.asarray(data['failure_code']),failed_iteration=jnp.asarray(data['failed_iteration']))
  tangent=jax.tree_util.tree_map(lambda x:jnp.zeros_like(x) if jnp.issubdtype(x.dtype,jnp.inexact) else np.zeros(x.shape,dtype=jax.dtypes.float0),carry)
  tangent=ocean.prepared.replace_variables(tangent,**{n:jnp.asarray(data['tangent_'+n]) for n in carry.variables.fields() if 'tangent_'+n in data})
  p={n:jnp.asarray(data['parameter_'+n]) if 'parameter_'+n in data else v for n,v in parameters.items()}
 _,dc=provider.tangent_step(carry,p,tangent,dp);base,_=ocean.prepared.step(carry,parameters=p);ocean.prepared.check_status(base)
 value,dvalue=jax.jvp(ocean.observe,(base,),(dc,))
 row=dict(step=step,source_snapshot=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),heat_jvp=float(dvalue[ocean.heat_index]),amoc_jvp=float(dvalue[ocean.amoc_index]),finite_differences=[])
 for epsilon in (1e-4,3e-5,1e-5,3e-6,1e-6,3e-7,1e-7):
  plus=jax.tree_util.tree_map(lambda x,dx:shifted(x,dx,epsilon),carry,tangent);minus=jax.tree_util.tree_map(lambda x,dx:shifted(x,dx,-epsilon),carry,tangent)
  pp=jax.tree_util.tree_map(lambda x,dx:shifted(x,dx,epsilon),p,dp);pm=jax.tree_util.tree_map(lambda x,dx:shifted(x,dx,-epsilon),p,dp)
  plus,_=ocean.prepared.step(plus,parameters=pp);minus,_=ocean.prepared.step(minus,parameters=pm)
  for c in (plus,minus):ocean.prepared.check_status(c)
  fd=(ocean.observe(plus)-ocean.observe(minus))/(2*epsilon)
  sample=dict(epsilon=epsilon,heat=float(fd[ocean.heat_index]),amoc=float(fd[ocean.amoc_index]),fields={})
  for name,mask in [('temp','maskT'),('salt','maskT'),('tke','maskW')]:
   wet=np.asarray(getattr(base.variables,mask)[2:-2,2:-2])>0
   a=np.asarray(getattr(dc.variables,name)[2:-2,2:-2,:,base.variables.tau]);f=np.asarray((getattr(plus.variables,name)[2:-2,2:-2,:,plus.variables.tau]-getattr(minus.variables,name)[2:-2,2:-2,:,minus.variables.tau])/(2*epsilon));err=np.where(wet,f-a,0);i=np.unravel_index(np.argmax(abs(err)),err.shape)
   sample['fields'][name]=dict(relative_error=float(np.linalg.norm(err)/max(np.linalg.norm(a[wet]),1e-30)),worst_index=[int(k) for k in i],worst_jvp=float(a[i]),worst_fd=float(f[i]))
  row['finite_differences'].append(sample)
 report['measurements'].append(row);save();print(step,row['heat_jvp'],[(s['epsilon'],s['heat'],s['fields']['tke']['relative_error']) for s in row['finite_differences']],flush=True)
report['status']='completed';save()
