from pathlib import Path
import hashlib,json,time
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure()
import jax.numpy as jnp
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from veros.core.numerics import calc_initial_conditions_kernel
from veros.routines import tracing_context
from scipy.optimize import minimize_scalar

root=Path('benchmarks/results/optimization-m2/current-verification')
source=root/'closure_equilibrium.json';parent=json.loads(source.read_text())
assert parent['status']=='error'
dataset=Path(parent['metrics']['refined_reference']['dataset'])
config=dict(setup='adjusted_basin',physics='fixed',mode='study',device='cpu',steps=None,spinup_steps=0,neutral_policy='nonstable')
start=time.perf_counter()
ocean=ResearchOcean(config,CASES['closure_equilibrium'])
with np.load(dataset) as data:
 tracers=data['train_tracers'];targets=data['train_vertical_correction'];scales=data['training_normalization']
features=[]
for state in tracers:
 carry=ocean.initial;vs=carry.variables
 changes={name:getattr(vs,name).at[2:-2,2:-2,:,vs.tau].set(jnp.asarray(value)) for name,value in zip(('temp','salt'),state)}
 carry=ocean.prepared.replace_variables(carry,**changes)
 shell=ocean.prepared._make_state(carry.variables)
 with tracing_context(),shell.variables.unlock():shell.variables.update(calc_initial_conditions_kernel(shell))
 features.append(np.tanh(np.asarray(shell.variables.Nsqr[2:-2,2:-2,:,vs.tau])/1e-5))
features=np.stack(features)
vs=ocean.initial.variables
mask=np.asarray(vs.maskW[2:-2,2:-2,:-1]);thickness=np.asarray(vs.dzt)[None,None,None,None,:]*np.asarray(vs.maskT[2:-2,2:-2])[None,None]
gradients=np.diff(tracers,axis=-1)/np.asarray(vs.dzw[:-1])[None,None,None,None,:]
target=targets[:,:,2:-2,2:-2]/scales[None,:,None,None,None]
def tendency(kappa):
 flux=np.zeros_like(tracers);flux[...,:-1]=kappa[:,None,:,:,:-1]*gradients*mask[None,None]
 return np.divide(flux-np.concatenate((np.zeros_like(flux[...,:1]),flux[...,:-1]),axis=-1),thickness,out=np.zeros_like(flux),where=thickness>0)/scales[None,:,None,None,None]
def profile(w1):
 active=np.broadcast_to(mask,features[...,:-1].shape)>0
 shift=float(np.max((w1*features[...,:-1])[active]));basis=tendency(1e-5*np.exp(w1*features-shift))
 bb=float(np.sum(basis*basis));amplitude=max(0,float(np.sum(basis*target))/bb) if bb else 0
 loss=float(np.sum((amplitude*basis-target)**2)/targets.size)
 return dict(w1=float(w1),w0=float(np.log(amplitude)-shift) if amplitude else None,loss=loss)
solver=next(c for c in parent['checks'] if c['name']=='closure solver convergence')['detail'];weights=solver['starts'][solver['selected_start']]['final']
loss=float(np.sum((tendency(1e-5*np.exp(weights[0]+weights[1]*features))-target)**2)/targets.size)
reported=next(c for c in parent['checks'] if c['name']=='reference-tendency fit reduced by 90%')['detail'][-1]
assert np.isclose(loss,reported,rtol=1e-8,atol=1e-12),(loss,reported)
grid=np.unique(np.concatenate((np.linspace(-30,30,2401),np.array([-1e5,-3e4,-1e4,-3e3,-1e3,-300,-100,100,300,1e3,3e3,1e4,3e4,1e5]))))
measurements=[profile(w) for w in grid];best=min(measurements,key=lambda r:r['loss'])
refined=minimize_scalar(lambda w:profile(w)['loss'],bounds=(best['w1']-.025,best['w1']+.025),method='bounded',options=dict(xatol=1e-10))
best=profile(refined.x)
report=dict(status='passed',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),reference=dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest()),dataset=dict(path=str(dataset),sha256=hashlib.sha256(dataset.read_bytes()).hexdigest()),reported_fit=dict(weights=weights,reported_loss=reported,reconstructed_loss=loss),profiled_best=best,measurements=measurements,training_threshold=.1*parent['metrics']['closure_representability']['initial_training_loss'],scope='Analytical positive-amplitude optimum at every sampled state-dependence weight; finite scan does not certify global exclusion.',seconds=time.perf_counter()-start)
write_result(root/'closure-equilibrium-profile-active-faces.json',report)
print(report['reported_fit'],best,flush=True)
