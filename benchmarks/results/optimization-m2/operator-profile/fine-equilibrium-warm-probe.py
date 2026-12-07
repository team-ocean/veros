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
import jax

root = Path('benchmarks/results/optimization-m2/fine-equilibrium-warm-investigation')
root.mkdir(parents=True, exist_ok=True)
config = dict(setup='adjusted_basin', physics='fixed', mode='study', device='cpu', steps=None, spinup_steps=0, neutral_policy='nonstable', artifact_directory=str(root))
path = root/'warm.json'
report = dict(status='running', config=config, provenance=collect(config, source_directory=root/'sources'), probe_source_snapshot=__file__, probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), solves=[])
start = time.perf_counter()
def save():
    report['seconds'] = time.perf_counter()-start
    write_result(path, report)
save()
original = ImplicitResponse.solve
def capture(self, inputs):
    adapter = self.mapping.__self__
    actual_initial = np.asarray(self.initial(inputs))
    state = actual_initial.copy()
    initial, parameters = adapter.construct(state, inputs)
    carry = initial
    warm_history = []
    for step in range(256,20001,256):
        carry = adapter.cycle_forward(carry, parameters, 256)
        adapter.prepared.check_status(carry)
        state = np.asarray(adapter.pack_final(carry, initial))
        residual = self.norm(state-np.asarray(self.mapping(state, inputs)))
        warm_history.append(dict(steps=step, residual=residual))
        report['warm_history'] = warm_history
        save()
        if residual < self.tolerance*.1:
            break
    initial_function = self.initial
    self.initial = lambda u:state.copy()
    self.cache.clear()
    try:
        result = original(self,inputs)
    finally:
        self.initial = initial_function
    result['initial_state'] = actual_initial

    adapter = self.mapping.__self__
    residual = result['state']-np.asarray(self.mapping(result['state'], result['inputs']))
    fields, offset = [], 0
    for name, indices, scale in adapter.state.fields:
        values = residual[offset:offset+indices.size]
        fields.append(dict(name=name, scaled_residual=float(np.max(abs(values),initial=0)), physical_residual=float(np.max(abs(values),initial=0))*float(scale)))
        offset += indices.size
    snapshot = root/f'solve-{len(report["solves"])}.npz'
    np.savez_compressed(snapshot, state=result['state'], inputs=result['inputs'], initial_state=result['initial_state'])
    report['solves'].append(dict(snapshot=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()), state_dimension=result['state'].size, residual=result['residual'], converged=result['converged'], stopping=result['stopping'], iterations=result['iterations'], residual_history=result['residual_history'], newton_solves=result['newton_solves'], fields=fields))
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
