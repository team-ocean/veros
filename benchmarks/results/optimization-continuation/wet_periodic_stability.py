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
root=Path(__file__).parent;path=root/'wet-periodic-stability.json';assert not path.exists()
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
import json
parent=root/'wet-periodic-native-retry.json';old=json.loads(parent.read_text())
assert old['status']=='passed' and all(c['passed'] for c in old['checks'])
assert {k:v for k,v in old['provenance']['source_sha256'].items() if k.startswith('veros/')}=={k:v for k,v in report['provenance']['source_sha256'].items() if k.startswith('veros/')}
report['parent_report']=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
report['audits']=[]
for depth in (0.,75.):
 candidate=prepared.with_wet_geometry(initial,opening_m=depth,channel=channel)
 result=prepared.periodic_response(candidate,observe=observe,period_steps=period,phases=(0,.25,.5,.75),tolerance=1e-9,max_cycles=32,ram_checkpoints=32,diagnostics=True)
 audit=dict(depth_m=depth,**{k:float(result[k]) for k in ('residual','spectral_radius','stability_residual','sensitivity_residual')},observations=np.asarray(result['observations']).tolist())
 report['audits'].append(audit);save()
 checks.require('full state residual '+str(depth),audit['residual']<1e-9,audit['residual'])
 margin=1-audit['spectral_radius']
 checks.require('stable branch '+str(depth),margin>0,audit['spectral_radius'])
 checks.require('resolved original eigenpair '+str(depth),audit['stability_residual']<min(1e-5,max(0,margin)),audit['stability_residual'])
 checks.require('resolved sensitivity '+str(depth),audit['sensitivity_residual']<1e-5,audit['sensitivity_residual'])
 if depth:
  checks.close('same independently audited opened mean',np.mean(result['observations']),old['metrics']['value'],rtol=1e-10,atol=1e-10)
report['scope']='Manufactured native two-hour periodic basin, closed/disconnected and opened topology. Current full stability diagnostics supplement the source-matched parent independent relaxation and derivative audit; no annual or global matrix acceptance.'
report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed';save()
