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
root=Path('benchmarks/results/optimization-m1/derivative-path');path=root/'first-step-prandtl-smoothed-products.json'
config=dict(setup='global_4deg',physics='default',mode='study',steps=1,spinup_steps=0,neutral_policy='nonstable',ram_checkpoints=16,disk_checkpoints=0,device='gpu')
start=time.perf_counter();report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_snapshots=[],fields={})
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save()
import importlib.util
helper=root/'prandtl-smoothing-helper.py'
spec=importlib.util.spec_from_file_location('prandtl_smoothing_probe',helper);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
report['prandtl_variant']=module.install_prandtl_smoothing(.01)
report['helper_snapshot']=dict(path=str(helper),sha256=hashlib.sha256(helper.read_bytes()).hexdigest())
ocean=ResearchOcean(config,CASES['perturbation_trajectory']);provider=Response(ocean,(2,3,6,7),config).finite_provider();provider.activate('tangent')
def restore(step,label):
 target=root/f'roundoff-first-step-state-{step}-{label}.npz'
 with np.load(target) as d:
  carry=ocean.prepared.replace_variables(ocean.initial,**{n:jnp.asarray(d[n]) for n in ocean.initial.variables.fields()})._replace(failure_code=jnp.asarray(d['failure_code']),failed_iteration=jnp.asarray(d['failed_iteration']))
  parameters={n[len('parameter_'):]:jnp.asarray(d[n]) for n in d.files if n.startswith('parameter_')}
  tangent=jax.tree_util.tree_map(lambda x:jnp.zeros_like(x) if jnp.issubdtype(x.dtype,jnp.inexact) else np.zeros(x.shape,dtype=jax.dtypes.float0),carry)
  tangent=ocean.prepared.replace_variables(tangent,**{n:jnp.asarray(d['tangent_'+n]) for n in carry.variables.fields() if 'tangent_'+n in d})
 report['source_snapshots'].append(dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
 return carry,parameters,tangent
base,p,dc=restore(520,'base');plus,pp,_=restore(520,'plus');minus,pm,_=restore(520,'minus');saved,_,_=restore(521,'base');epsilon=1e-6
fd_input=jax.tree_util.tree_map(lambda a,b:(a-b)/(2*epsilon) if jnp.issubdtype(a.dtype,jnp.inexact) else np.zeros(a.shape,dtype=jax.dtypes.float0),plus,minus)
dp=jax.tree_util.tree_map(jnp.zeros_like,p);fd_dp=jax.tree_util.tree_map(lambda a,b:(a-b)/(2*epsilon),pp,pm)
_,out_tangent=provider.tangent_step(base,p,dc,dp);_,out_fd_input=provider.tangent_step(base,p,fd_input,fd_dp)
final,_=ocean.prepared.step(base,parameters=p);plus,_=ocean.prepared.step(plus,parameters=pp);minus,_=ocean.prepared.step(minus,parameters=pm)
for carry in (final,plus,minus):ocean.prepared.check_status(carry)
for name in final.variables.fields():
 value=getattr(final.variables,name)
 if not jnp.issubdtype(value.dtype,jnp.inexact):continue
 v=np.asarray(value);ad=np.asarray(getattr(out_tangent.variables,name));linear=np.asarray(getattr(out_fd_input.variables,name));fd=np.asarray((getattr(plus.variables,name)-getattr(minus.variables,name))/(2*epsilon));saved_value=np.asarray(getattr(saved.variables,name))
 dims=final.variables.__metadata__[name].dims or ()
 if 'timesteps' in dims:
  axis=dims.index('timesteps');tau=int(final.variables.tau);v,ad,linear,fd,saved_value=[np.take(a,tau,axis=axis) for a in (v,ad,linear,fd,saved_value)]
 if v.ndim>=2 and v.shape[:2]==(94,44):v,ad,linear,fd,saved_value=[a[2:-2,2:-2] for a in (v,ad,linear,fd,saved_value)]
 error=fd-ad;linear_error=fd-linear;index=np.unravel_index(np.argmax(np.abs(error)),v.shape) if v.size else ()
 denominator=max(np.linalg.norm(ad),np.linalg.norm(fd),1e-30)
 report['fields'][name]=dict(jvp_norm=float(np.linalg.norm(ad)),fd_norm=float(np.linalg.norm(fd)),accumulated_relative_error=float(np.linalg.norm(error)/denominator),fd_input_relative_error=float(np.linalg.norm(linear_error)/max(np.linalg.norm(linear),np.linalg.norm(fd),1e-30)),primal_saved_max_error=float(np.max(np.abs(v-saved_value),initial=0)),worst_index=[int(i) for i in index],worst_base=float(v[index]) if v.size else 0,worst_jvp=float(ad[index]) if v.size else 0,worst_fd=float(fd[index]) if v.size else 0,worst_fd_input_jvp=float(linear[index]) if v.size else 0)
report['status']='completed';save()
rows=sorted([(n,r) for n,r in report['fields'].items() if max(r['jvp_norm'],r['fd_norm'])>1e-10],key=lambda item:item[1]['fd_input_relative_error'],reverse=True)
for name,row in rows[:22]:print(name,row,flush=True)
