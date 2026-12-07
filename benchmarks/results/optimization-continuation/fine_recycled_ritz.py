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

root = Path('benchmarks/results/optimization-continuation/fine-recycled-ritz')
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

from scipy.sparse.linalg import LinearOperator,lgmres
rng=np.random.default_rng(35)
report['inverse_trials']=[]
outer_vectors=[]
for label,rhs in [('random',rng.normal(size=state.size)),('indexed_sine',np.sin(np.arange(state.size)+1)),('independent_random',rng.normal(size=state.size))]:
    begin=time.perf_counter();calls=[0]
    def apply(vector):
        calls[0]+=1
        return vector-np.asarray(engine.polynomial_product(state,inputs,vector,transpose=False)[0])
    transformed_rhs=np.asarray(engine.polynomial_product(state,inputs,rhs,transpose=False)[1])
    operator=LinearOperator((state.size,state.size),matvec=apply,dtype=state.dtype)
    solution,info=lgmres(operator,transformed_rhs,rtol=1e-9,atol=0,inner_m=50,outer_k=20,maxiter=12,outer_v=outer_vectors)
    residual=float(np.max(abs(engine.operator(state,inputs)@solution-rhs))/np.max(abs(rhs)))
    report['inverse_trials'].append(dict(label=label,info=int(info),original_residual=residual,operator_calls=calls[0],recycled_vectors=len(outer_vectors),seconds=time.perf_counter()-begin))
    save();print(report['inverse_trials'][-1],flush=True)
    basis=np.column_stack([entry[0] for entry in outer_vectors])
    u,singular,_=np.linalg.svd(basis,full_matrices=False)
    q=u[:,singular>1e-10*singular[0]]
    original=engine.operator(state,inputs)
    aq=np.column_stack([v-original@v for v in q.T])
    h=q.T@aq
    eigenvalues,eigenvectors=np.linalg.eig(h)
    audits=[]
    for index in np.argsort(abs(eigenvalues))[::-1]:
        value=eigenvalues[index];vector=q@eigenvectors[:,index]
        residual=float(np.linalg.norm(vector-original@vector-value*vector)/np.linalg.norm(vector))
        audits.append(dict(value_real=float(value.real),value_imag=float(value.imag),modulus=float(abs(value)),original_residual=residual))
    report.setdefault('ritz_trials',[]).append(dict(label=label,basis_rank=q.shape[1],pairs=audits))
    snapshot=root/('basis-'+label+'.npz');np.savez_compressed(snapshot,basis=q,projected=h,state=state,inputs=inputs)
    report.setdefault('basis_snapshots',[]).append(dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()))
    save();print('ritz',label,audits[:4],flush=True)

report['scope']='Candidate Rayleigh-Ritz pairs from retained inverse augmentation vectors, with independent original-map residuals. Full dominant-spectrum coverage remains unverified. Recycled LGMRES pilot for the same polynomial inverse. The original one-step equation residual and unchanged 1e-9 internal stopping tolerance are checked; this is not a full-spectrum stability certificate.'
report['status']='passed' if all(t['info']==0 and t['original_residual']<1e-5 for t in report['inverse_trials']) else 'failed'
save()
