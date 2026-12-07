from pathlib import Path
import hashlib
import time
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure()
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from veros.adjustment import ImplicitResponse
from veros.integration import PreparedIntegrator
import jax.numpy as jnp

root = Path('benchmarks/results/optimization-m2/fine-analytic-forcing-investigation')
root.mkdir(parents=True, exist_ok=True)
config = dict(setup='adjusted_basin', physics='fixed', mode='study', device='cpu', steps=None, spinup_steps=0, neutral_policy='nonstable', artifact_directory=str(root))
path = root/'analytic.json'
report = dict(status='running', config=config, provenance=collect(config, source_directory=root/'sources'), probe_source_snapshot=__file__, probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), solves=[])
start = time.perf_counter()
def save():
    report['seconds'] = time.perf_counter()-start
    write_result(path, report)
save()
equilibrium = PreparedIntegrator.equilibrium_response
def analytic_forcing(self, carry, **kwargs):
    vs = carry.variables
    meridional = jnp.cos(jnp.pi*vs.yt[None,:,None]/200000)
    zonal = jnp.sin(2*jnp.pi*vs.xt[:,None,None]/160000)
    target = (10+0.002*vs.zt[None,None,:]+0.15*meridional+0.01*zonal)*vs.maskT
    salinity = (35-0.005*meridional)*vs.maskT
    carry = self.replace_variables(carry,basin_temperature_target=target,basin_salinity_target=salinity)
    return equilibrium(self,carry,**kwargs)
PreparedIntegrator.equilibrium_response = analytic_forcing
report['change'] = 'Evaluate the existing analytic basin restoring targets on the refined coordinates.'
original = ImplicitResponse.solve
def capture(self, inputs):
    result = original(self, inputs)
    adapter = self.mapping.__self__
    residual = result['state']-np.asarray(self.mapping(result['state'], result['inputs']))
    fields, offset = [], 0
    for name, indices, scale in adapter.state.fields:
        values = residual[offset:offset+indices.size]
        fields.append(dict(name=name, scaled_residual=float(np.max(abs(values),initial=0)), physical_residual=float(np.max(abs(values),initial=0))*float(scale)))
        offset += indices.size
    snapshot = root/f'solve-{len(report["solves"])}.npz'
    np.savez_compressed(snapshot, state=result['state'], inputs=result['inputs'], initial_state=result['initial_state'])
    initial, _ = adapter.construct(result['state'],result['inputs'])
    nsqr = np.asarray(initial.variables.Nsqr[...,initial.variables.tau])[np.asarray(initial.variables.maskW)>0]
    report['solves'].append(dict(wet_stratification=dict(minimum=float(nsqr.min()),negative_faces=int(np.sum(nsqr<0)),near_neutral_faces=int(np.sum(abs(nsqr)<1e-12))),snapshot=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()), state_dimension=result['state'].size, residual=result['residual'], converged=result['converged'], stopping=result['stopping'], iterations=result['iterations'], residual_history=result['residual_history'], newton_solves=result['newton_solves'], fields=fields))
    save()
    return result
ImplicitResponse.solve = capture
ocean = ResearchOcean(config, CASES['closure_equilibrium'])
reference = ocean.prepared.reference_tracer_tendencies(ocean.initial,n_states=8,seed=31,refinement=2,projection='conservative',withheld_seed=47)
report['reference'] = reference['metadata']
save()
try:
    reference['response_target']('equilibrium',steps=1,heldout=True)
    report['status'] = 'passed'
except Exception as error:
    report.update(status='captured_unresolved' if report['solves'] else 'error', error=str(error))
save()
