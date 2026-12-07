"""Native periodic adjustment across an opened passage, with independent relaxation."""
from pathlib import Path
import sys,time,hashlib
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax,jax.numpy as jnp,numpy as np
from veros import veros_routine,runtime_settings
from benchmarks.ad_demos.bathymetry import make_simulation
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
root=Path(__file__).parent;path=root/'wet-periodic-native-retry.json';assert not path.exists()
start=time.perf_counter();report=dict(status='running',config=dict(setup='adjusted_basin'),provenance=collect(dict(setup='adjusted_basin'),source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());checks=Checks()
def save():
 report.update(seconds=time.perf_counter()-start,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
indices=np.ones((8,10),int);indices[4,:]=0
sim=make_simulation(bottom_indices=indices,wind=0,enable_tempsalt_sources=True,enable_ray_friction=True,r_ray=1/3000)
report['settings']=dict(sim.state.settings.items());save()
period=24
@veros_routine(supports_compilation=True)
def forcing(state):
 vs=state.variables
 target=10+.001*vs.ht[...,None]+.01*jnp.cos(2*jnp.pi*vs.time/(period*state.settings.dt_tracer))
 vs.temp_source=(target-vs.temp[...,vs.tau])*vs.maskT/3000
 vs.salt_source=(35-vs.salt[...,vs.tau])*vs.maskT/3000
@veros_routine(supports_compilation=True)
def rebuild(state):pass
sim.set_forcing=forcing;sim.rebuild_wet_forcing=rebuild
prepared=sim.prepare_integrator(record_diagnostics=());initial=prepared.pack(sim.state)
channel=jnp.zeros((8,10),bool).at[4,5].set(True)
def controls(z):return prepared.with_wet_geometry(initial,opening_m=75+5*z,channel=channel)
def observe(c):return c.variables.temp[6,7,-1,c.variables.tau]+.1*c.variables.u[6,7,-1,c.variables.tau]
def values(z):return prepared.periodic_response(controls(z),observe=observe,period_steps=period,phases=(0,.25,.5,.75),tolerance=1e-9,max_cycles=32,ram_checkpoints=32,diagnostics=False)['observations']
def loss(z):return jnp.mean(values(z))
point=jnp.asarray(0.)
value,gradient=jax.value_and_grad(loss)(point)
tangent=jax.jvp(loss,(point,),(jnp.asarray(1.),))[1]
checks.close('opened periodic contraction',tangent,gradient,rtol=1e-6,atol=1e-8)
checks.require('nonzero opened periodic derivative',abs(float(gradient))>1e-6,float(gradient))
checks.metrics.update(value=float(value),gradient=float(gradient))
adapters=list(prepared._adjusted_responses.values());checks.require('adjusted opened topology is active',all(bool(a.inputs.unpack(next(iter(e.cache.values()))['inputs'])[0].variables.maskT[6,7,-1]) for a,e in adapters),None)
for a,e in adapters:
 for i,cached in enumerate(e.cache.values()):
  checks.require('full opened periodic state residual '+str(i),cached['converged'] and cached['residual']<1e-9,cached['residual'])
advance=jax.jit(lambda c,n:jax.lax.fori_loop(0,n,lambda i,x:prepared.step(x)[0],c))
def forward(z,shift=0):
 c=controls(z)
 if shift:c=prepared.replace_variables(c,temp=c.variables.temp+shift*c.variables.maskT[...,None])
 c=advance(c,100*period);prepared.check_status(c);samples=[]
 for index in range(4):
  if index:c=advance(c,period//4)
  samples.append(observe(c))
 return jnp.mean(jnp.stack(samples))
checks.close('independent opened periodic mean',forward(point),value,rtol=1e-7,atol=1e-7)
checks.close('independent changed-start mean',forward(point,.2),value,rtol=1e-7,atol=1e-7)
for epsilon in (.1,.03):checks.close('independent opened periodic derivative '+str(epsilon),(forward(point+epsilon)-forward(point-epsilon))/(2*epsilon),gradient,rtol=2e-3,atol=1e-8)
report['scope']='Native manufactured two-hour periodic forcing, constant-mixing surface-pressure basin and an opened passage. Diagnostics-free implicit products are checked against independent long ordinary relaxation; no annual/global climate or full stability acceptance.'
report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed';save()
