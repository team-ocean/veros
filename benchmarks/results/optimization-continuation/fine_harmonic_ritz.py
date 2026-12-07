from pathlib import Path
import hashlib
import json
import time
import numpy as np
from benchmarks.ad_demos.baseline import configure

configure()
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from veros.adjustment import ImplicitResponse

root = Path('benchmarks/results/optimization-continuation/fine-harmonic-ritz')
root.mkdir(parents=True, exist_ok=True)
parent = Path('benchmarks/results/optimization-m2/fine-analytic-forcing-investigation/analytic.json')
previous = json.loads(parent.read_text())
snapshot = Path(previous['solves'][0]['snapshot']['path'])
with np.load(snapshot) as data:
    state, inputs = data['state'], data['inputs']
config = dict(previous['config'], artifact_directory=str(root))
path = root/'products.json'
start = time.perf_counter()
report = dict(status='running', config=config, provenance=collect(config, source_directory=root/'sources'),
              probe_source_snapshot=__file__, probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              parent_report=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
              state_snapshot=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()))
def save():
    report['seconds'] = time.perf_counter()-start
    write_result(path,report)
save()
engines = []
def capture(self,u):
    report['input_equality'] = bool(np.array_equal(np.asarray(u),inputs))
    save()
    adapter = self.mapping.__self__
    saved_carry, saved_parameters = adapter.inputs.unpack(inputs)
    current_carry, current_parameters = adapter.inputs.unpack(np.asarray(u))
    differences = []
    for name, old in saved_carry.variables.items():
        new = np.asarray(getattr(current_carry.variables,name))
        old = np.asarray(old)
        if not np.array_equal(old,new):
            differences.append(dict(name=name,max_error=float(np.max(abs(old-new))),different_entries=int(np.sum(old!=new))))
    report['reconstructed_input_differences'] = differences
    report['parameter_equality'] = all(np.array_equal(saved_parameters[k],v) for k,v in current_parameters.items())
    self.captured_inputs = np.asarray(u).copy()
    engines.append(self)
    raise RuntimeError('Captured fine engine')
ImplicitResponse.solve = capture
ocean = ResearchOcean(config,CASES['closure_equilibrium'])
reference = ocean.prepared.reference_tracer_tendencies(ocean.initial,n_states=8,seed=31,refinement=2,projection='conservative',withheld_seed=47)
try:
    reference['response_target']('equilibrium',steps=1,heldout=True)
except Exception:
    assert len(engines)==1
engine = engines[0]
adapter = engine.mapping.__self__
report['saved_residual'] = float(np.max(abs(state-np.asarray(engine.mapping(state,inputs)))))
inputs = engine.captured_inputs
report['current_residual'] = float(np.max(abs(state-np.asarray(engine.mapping(state,inputs)))))
save()
assert report['current_residual'] < 1e-11, 'Saved state does not resolve the current refined equation'

from scipy.linalg import eig
basis_parent=Path('benchmarks/results/optimization-continuation/fine-recycled-ritz/products.json')
record=json.loads(basis_parent.read_text());last=record['basis_snapshots'][-1];source=Path(last['path'])
assert hashlib.sha256(source.read_bytes()).hexdigest()==last['sha256']
with np.load(source) as data:
    q=data['basis'];assert np.array_equal(data['state'],state);assert np.array_equal(data['inputs'],inputs)
report['basis_parent']=dict(path=str(basis_parent),sha256=hashlib.sha256(basis_parent.read_bytes()).hexdigest(),snapshot=last)
begin=time.perf_counter();operator=engine.operator(state,inputs)
bq=np.column_stack([operator@v for v in q.T]);aq=q-bq
report['operator_calls_for_projection']=q.shape[1]
snapshot=root/'basis-products.npz';np.savez_compressed(snapshot,basis=q,mapped_basis=aq,state=state,inputs=inputs)
report['basis_products']=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
report['projections']=[]
for label,matrix,right in [('ordinary',q.T@aq,None),('harmonic',bq.T@bq,bq.T@q)]:
    if right is None:values,vectors=np.linalg.eig(matrix)
    else:
        values,vectors=eig(matrix,right);values=1-values
    audits=[]
    for i in np.argsort(abs(values))[::-1]:
        value=values[i]
        if not np.isfinite(value):continue
        vector=q@vectors[:,i]
        residual=float(np.linalg.norm(vector-operator@vector-value*vector)/np.linalg.norm(vector))
        margin=max(0,1-abs(value))
        audits.append(dict(value_real=float(value.real),value_imag=float(value.imag),modulus=float(abs(value)),original_residual=residual,resolved_candidate=bool(residual<min(1e-5,margin))))
    report['projections'].append(dict(method=label,pairs=audits));save();print(label,audits[:4],flush=True)
report['seconds_for_projection']=time.perf_counter()-begin
report['scope']='Harmonic and ordinary Ritz projections of saved inverse augmentation directions. No inverse solves repeated. Every candidate is checked with the current original map; projected pairs do not certify full dominant-spectrum coverage.'
report['status']='measured';save()
