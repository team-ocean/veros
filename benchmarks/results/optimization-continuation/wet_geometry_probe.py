from pathlib import Path
import sys,time,json
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax,jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.bathymetry import make_simulation
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import Checks
sys.path.insert(0,str(Path(__file__).parent))
from wet_geometry_prototype import opening
root=Path(__file__).parent;path=root/'wet-geometry-probe.json';assert not path.exists()
start=time.perf_counter();report=dict(status='running',config=dict(setup='adjusted_basin'),provenance=collect(dict(setup='adjusted_basin'),source_directory=root/'sources'));checks=Checks()
def save():
 report.update(seconds=time.perf_counter()-start,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
indices=np.ones((8,10),dtype=int);indices[4,:]=0
sim=make_simulation(bottom_indices=indices,wind=0)
prepared=sim.prepare_integrator(record_diagnostics=());initial=prepared.pack(sim.state)
vs=initial.variables
initial=prepared.replace_variables(initial,temp=10*jnp.broadcast_to(vs.maskT[...,None],vs.temp.shape),salt=35*jnp.broadcast_to(vs.maskT[...,None],vs.salt.shape))
channel=jnp.zeros((8,10),bool).at[4,5].set(True)
controlled=lambda z:opening(prepared,initial,z,channel)
point=jnp.asarray(75.)
candidate=jax.jit(controlled)(point);prepared.check_status(candidate)
for name,grid,area in [('temp','T',vs.area_t),('salt','T',vs.area_t),('u','U',vs.area_u),('v','V',vs.area_v),('dtemp','T',vs.area_t)]:
 def inventory(c):return jnp.sum(getattr(c.variables,name)[2:-2,2:-2]*(area[2:-2,2:-2,None]*vs.dzt*getattr(c.variables,'hfac'+grid)[2:-2,2:-2])[...,None],axis=(0,1,2))
 before,after=inventory(initial),inventory(candidate)
 checks.close(name+' inventory',after,before,rtol=1e-12,atol=1e-8)
checks.require('positive salt',bool(jnp.all(candidate.variables.salt[candidate.variables.maskT]>0)),None)
final=prepared.advance(candidate,n_steps=3)[0];prepared.check_status(final)
for name in ('u','v','w'):checks.close('resting '+name,getattr(final.variables,name),0,atol=1e-12)
# A nonuniform initial column field supplies a nontrivial geometry product.
pattern=jnp.sin(jnp.arange(8)[:,None]+jnp.arange(10)[None,:])
initial=prepared.replace_variables(initial,temp=initial.variables.temp.at[2:-2,2:-2].add(.01*pattern[...,None,None]*initial.variables.maskT[2:-2,2:-2,:,None]))
def objective(z):
 c=prepared.advance(controlled(z),n_steps=2)[0];return jnp.sum(c.variables.temp[2:-2,2:-2,:,c.variables.tau]*pattern[...,None])
gradient=jax.grad(objective)(point);tangent=jax.jvp(objective,(point,),(jnp.asarray(1.),))[1]
checks.close('geometry contraction',tangent,gradient,rtol=1e-8,atol=1e-10)
checks.require('nonzero opening gradient',abs(float(gradient))>1e-10,float(gradient))
for epsilon in (.01,.001):checks.close('opening finite difference '+str(epsilon),(objective(point+epsilon)-objective(point-epsilon))/(2*epsilon),gradient,rtol=2e-3,atol=1e-8)
realized=opening(prepared,initial,point,channel,realized=True);prepared.check_status(prepared.advance(realized,n_steps=2)[0])
checks.require('realized full cells',bool(jnp.all((realized.variables.hfacT==0)|(realized.variables.hfacT==1))),None)
report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed';report['scope']='Prototype explicit dry-column channel in Cartesian basin; pooled conservative inventory initialization, no named global channel or public API.';save()
