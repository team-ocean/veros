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

root = Path('benchmarks/results/optimization-continuation/fine-powered-256')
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
import jax
import jax.numpy as jnp
from scipy.sparse.linalg import LinearOperator, eigs, gmres, ArpackNoConvergence
power = 256
zeros = jnp.zeros_like(inputs)
@jax.jit
def polynomial(vector):
    def step(index, values):
        current, total = values
        mapped, code, iteration = adapter.equilibrium_product(state,inputs,current,zeros)
        return mapped,total+current
    return jax.lax.fori_loop(0,power,step,(vector,jnp.zeros_like(vector)))
direction = 1e-3*np.sin(np.arange(state.size)+1)
begin = time.perf_counter()
powered,total = jax.block_until_ready(polynomial(direction))
report['compile_seconds'] = time.perf_counter()-begin
report['parity_scope']='Public compiled timestep composed 256 times; original eigenpair residuals required.'
ordinary,ordinary_total = direction.copy(),np.zeros_like(direction)
for _ in range(power):
    ordinary_total += ordinary
    ordinary = np.asarray(engine.product(state,inputs,ordinary,np.zeros_like(inputs)))
report['polynomial_parity'] = dict(power=power,product_max_error=float(np.max(abs(powered-ordinary))),sum_max_error=float(np.max(abs(total-ordinary_total))))
np.testing.assert_allclose(powered,ordinary,rtol=1e-10,atol=1e-10)
np.testing.assert_allclose(total,ordinary_total,rtol=1e-10,atol=1e-10)
calls = 0
def apply(vector):
    global calls
    calls += 1
    if calls%8==0:
        report['operator_calls']=calls;save();print('Powered calls',calls,flush=True)
    return np.asarray(polynomial(vector)[0])
operator = LinearOperator((state.size,state.size),matvec=apply,dtype=state.dtype)
save()
begin = time.perf_counter()
try:
    values,vectors = eigs(operator,k=4,which='LM',tol=1e-6,ncv=32,maxiter=40,v0=np.random.default_rng(19).normal(size=state.size))
    audits = []
    for value,vector in zip(values,vectors.T):
        mapped = np.asarray(engine.product(state,inputs,vector.real,np.zeros_like(inputs)))+1j*np.asarray(engine.product(state,inputs,vector.imag,np.zeros_like(inputs)))
        original_value = np.vdot(vector,mapped)/np.vdot(vector,vector)
        residual = np.linalg.norm(mapped-original_value*vector)/np.linalg.norm(vector)
        audits.append(dict(powered_eigenvalue=[float(value.real),float(value.imag)],original_eigenvalue=[float(original_value.real),float(original_value.imag)],original_ritz_residual=float(residual),spectral_radius=float(abs(original_value))))
    report['stability'] = dict(stopping='converged',audits=audits,operator_calls=calls,seconds=time.perf_counter()-begin,power=power,arnoldi_vectors=120,max_iterations=200)
except ArpackNoConvergence as error:
    report['stability'] = dict(stopping='iteration_limit',error=str(error),converged_eigenpairs=int(error.eigenvalues.size),operator_calls=calls,seconds=time.perf_counter()-begin,power=power,arnoldi_vectors=120,max_iterations=200)
save()
report['status']='measured'
save()
