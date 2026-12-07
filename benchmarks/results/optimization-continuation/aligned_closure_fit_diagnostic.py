"""Reconstruct a saved corrected tendency fit without reference rollouts."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
from scipy.optimize import minimize
from benchmarks.ad_demos.research_ocean import ResearchOcean,closure_law
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.tracer_reference import vertical_flux_tendencies
from benchmarks.ad_demos.__main__ import write_result
from veros.core.numerics import calc_initial_conditions_kernel
from veros.routines import tracing_context

root=Path(__file__).parent
output=root/'aligned-closure-fit-diagnostic.json'
assert not output.exists()
parent=root/'closure-trajectory-aligned/result.json'
case=json.loads(parent.read_text())
ref=case['metrics']['refined_reference']
assert hashlib.sha256(Path(ref['dataset']).read_bytes()).hexdigest()==ref['sha256']
started=time.perf_counter()
ocean=ResearchOcean(case['config'],CASES['closure_trajectory'])
with np.load(ref['dataset']) as data:
    tracers=data['train_tracers'];target=jnp.asarray(data['train_vertical_correction'])
    scale=jnp.asarray(data['training_normalization'])[:,None,None,None]
states=[]
for sample in tracers:
    v=ocean.initial.variables
    c=ocean.prepared.replace_variables(ocean.initial,
       temp=v.temp.at[2:-2,2:-2].set(jnp.repeat(jnp.asarray(sample[0])[...,None],3,axis=-1)),
       salt=v.salt.at[2:-2,2:-2].set(jnp.repeat(jnp.asarray(sample[1])[...,None],3,axis=-1)))
    state=ocean.prepared._make_state(c.variables)
    with tracing_context(),state.variables.unlock():
        state.variables.update(calc_initial_conditions_kernel(state))
    states.append(state.variables)

def residual(w):
    return jnp.stack([(vertical_flux_tendencies(v,closure_law(v,w))-t)/scale for v,t in zip(states,target)])
loss=jax.jit(lambda w:jnp.mean(residual(w)**2))
vg=jax.jit(jax.value_and_grad(loss))
hessian=jax.jit(jax.hessian(loss))
point=np.asarray(case['metrics']['tendency_weights'])
old_loss=case['metrics']['tendency_training_history'][-1]
value,gradient=vg(point)
np.testing.assert_allclose(float(value),old_loss,rtol=1e-12,atol=1e-12)
np.testing.assert_allclose(float(loss(jnp.zeros(2))),case['metrics']['closure_representability']['initial_training_loss'],rtol=1e-12,atol=1e-12)
h=np.asarray(hessian(point));eigen=np.linalg.eigvalsh(h)
trace=[]
def pair(x):
    v,g=vg(jnp.asarray(x));return float(v),np.asarray(g)
def callback(x):
    v,g=pair(x);trace.append(dict(point=x.tolist(),loss=v,gradient_norm=float(np.linalg.norm(g))))
fit=minimize(pair,point,jac=True,hess=lambda x:np.asarray(hessian(jnp.asarray(x))),method='trust-exact',callback=callback,
             options=dict(gtol=1e-7,maxiter=64))
final,g=pair(fit.x)
result=dict(status='passed' if np.linalg.norm(g)<=1e-7 else 'failed',
            producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
            parent=dict(path=str(parent.resolve()),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
            dataset=ref['dataset'],dataset_sha256=ref['sha256'],
            initial_point=point.tolist(),initial_loss=float(value),initial_gradient=np.asarray(gradient).tolist(),
            initial_hessian=h.tolist(),initial_hessian_eigenvalues=eigen.tolist(),
            final_point=fit.x.tolist(),final_loss=final,final_gradient=g.tolist(),trace=trace,
            scipy=dict(success=bool(fit.success),message=str(fit.message),iterations=int(fit.nit)),
            seconds=time.perf_counter()-started,new_reference_rollouts=0,
            scope='Saved corrected tendency dataset reconstructed through native EOS; same objective, unbounded weights and original 1e-7 gradient criterion. Diagnoses exact-curvature refinement, not independent full circulation acceptance.')
write_result(output,result)
print({k:v for k,v in result.items() if k not in ('trace','parent','producer','initial_hessian')})
