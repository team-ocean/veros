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

root = Path('benchmarks/results/optimization-continuation/fine-inverse-arnoldi')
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

from scipy.sparse.linalg import LinearOperator, lgmres

basis_parent = Path('benchmarks/results/optimization-continuation/fine-harmonic-ritz/products.json')
basis_record = json.loads(basis_parent.read_text())
source = Path(basis_record['basis_products']['path'])
assert hashlib.sha256(source.read_bytes()).hexdigest() == basis_record['basis_products']['sha256']
with np.load(source) as data:
    q, aq = data['basis'], data['mapped_basis']
    assert np.array_equal(data['state'], state)
    assert np.array_equal(data['inputs'], inputs)
values, coefficients = np.linalg.eig(q.T @ aq)
seed = np.real(q @ coefficients[:, np.argmax(abs(values))])
seed /= np.linalg.norm(seed)
report['basis_parent'] = dict(path=str(basis_parent), sha256=hashlib.sha256(basis_parent.read_bytes()).hexdigest(),
                              snapshot=basis_record['basis_products'])
report['scope'] = ('Sixteen-step orthogonal inverse Arnoldi seeded by a saved near-unit candidate. '
                   'Each inverse keeps the original inner stopping and equation residual gates. '
                   'Independent original-map eigenpair checks can resolve an unstable candidate; '
                   'near-one targeting does not certify dominant-spectrum coverage or stable acceptance.')
report['inverse_steps'], report['extractions'] = [], []
outer_vectors = []
vectors = [seed]
hessenberg = np.zeros((17, 16))
original = engine.operator(state, inputs)
for iteration in range(16):
    begin = time.perf_counter()
    calls = [0]
    def apply(v):
        calls[0] += 1
        return v - np.asarray(engine.polynomial_product(state, inputs, v, transpose=False)[0])
    operator = LinearOperator((state.size, state.size), matvec=apply, dtype=state.dtype)
    rhs = vectors[iteration]
    transformed_rhs = np.asarray(engine.polynomial_product(state, inputs, rhs, transpose=False)[1])
    solution, info = lgmres(operator, transformed_rhs, rtol=1e-9, atol=0, inner_m=50,
                           outer_k=20, maxiter=12, outer_v=outer_vectors)
    inner_error = float(np.max(abs(original @ solution - rhs)) / np.max(abs(rhs)))
    row = dict(iteration=iteration+1, inner_info=int(info), inner_original_residual=inner_error,
               operator_calls=calls[0], seconds=time.perf_counter()-begin)
    report['inverse_steps'].append(row)
    save()
    if info != 0 or inner_error >= 1e-5:
        report['stopping'] = 'unresolved_inner_solve'
        break
    # Twice reorthogonalized Arnoldi for (I-A)^-1, rather than independent inverse iterations.
    basis = np.column_stack(vectors)
    next_vector = solution.copy()
    for _ in range(2):
        projections = basis.T @ next_vector
        hessenberg[:iteration+1, iteration] += projections
        next_vector -= basis @ projections
    hessenberg[iteration+1, iteration] = np.linalg.norm(next_vector)
    if hessenberg[iteration+1, iteration] < 1e-12:
        report['stopping'] = 'arnoldi_breakdown'
        break
    vectors.append(next_vector / hessenberg[iteration+1, iteration])
    if (iteration+1) % 4:
        continue
    inverse_values, rotation = np.linalg.eig(hessenberg[:iteration+1, :iteration+1])
    values = 1 - 1 / inverse_values
    audits = []
    for index in np.argsort(abs(values))[::-1][:6]:
        value = values[index]
        vector = basis @ rotation[:, index]
        residual = float(np.linalg.norm(vector - original @ vector - value*vector) / np.linalg.norm(vector))
        audits.append(dict(value_real=float(value.real), value_imag=float(value.imag), modulus=float(abs(value)),
                           original_residual=residual,
                           resolved_unstable=bool(abs(value)>1 and residual<min(1e-5, abs(value)-1))))
    report['extractions'].append(dict(iteration=iteration+1, pairs=audits))
    snapshot = root / ('arnoldi-'+str(iteration+1)+'.npz')
    np.savez_compressed(snapshot, basis=np.column_stack(vectors), hessenberg=hessenberg, state=state, inputs=inputs)
    report['extractions'][-1]['snapshot'] = dict(path=str(snapshot), sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
    save()
    print(iteration+1, audits, flush=True)
    if any(pair['resolved_unstable'] for pair in audits):
        report['stopping'] = 'resolved_unstable_candidate'
        break
else:
    report['stopping'] = 'bounded_arnoldi_limit'
report['status'] = 'measured'
save()

