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

root = Path('benchmarks/results/optimization-continuation/fine-inverse-refinement')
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
parent=Path('benchmarks/results/optimization-continuation/fine-harmonic-ritz/products.json');previous_basis=json.loads(parent.read_text());source=Path(previous_basis['basis_products']['path'])
assert hashlib.sha256(source.read_bytes()).hexdigest()==previous_basis['basis_products']['sha256']
with np.load(source) as data:
    q,aq=data['basis'],data['mapped_basis'];assert np.array_equal(data['state'],state);assert np.array_equal(data['inputs'],inputs)
values,coefficients=np.linalg.eig(q.T@aq);vector=np.real(q@coefficients[:,np.argmax(abs(values))]);vector/=np.linalg.norm(vector)
original=engine.operator(state,inputs);outer_vectors=[];vectors=[vector];mapped=[vector-original@vector]
report['iterations']=[];report['basis_parent']=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),snapshot=previous_basis['basis_products'])
for iteration in range(1,5):
    begin=time.perf_counter();calls=[0]
    def apply(v):
        calls[0]+=1
        return v-np.asarray(engine.polynomial_product(state,inputs,v,transpose=False)[0])
    operator=LinearOperator((state.size,state.size),matvec=apply,dtype=state.dtype)
    rhs=np.asarray(engine.polynomial_product(state,inputs,vector,transpose=False)[1])
    solution,info=lgmres(operator,rhs,rtol=1e-9,atol=0,inner_m=50,outer_k=20,maxiter=12,outer_v=outer_vectors)
    inner_error=float(np.max(abs(original@solution-vector))/np.max(abs(vector)))
    row=dict(iteration=iteration,inner_info=int(info),inner_original_residual=inner_error,operator_calls=calls[0],seconds=time.perf_counter()-begin)
    report['iterations'].append(row);save()
    if info!=0 or inner_error>=1e-5:break
    vector=solution/np.linalg.norm(solution);vectors.append(vector);mapped.append(vector-original@vector)
    basis,singular,rotation=np.linalg.svd(np.column_stack(vectors),full_matrices=False)
    keep=singular>1e-10*singular[0];basis=basis[:,keep]
    abasis=np.column_stack(mapped)@rotation.T[:,keep]/singular[keep]
    values,coefficients=np.linalg.eig(basis.T@abasis);audits=[]
    for index in np.argsort(abs(values))[::-1]:
        value=values[index];v=basis@coefficients[:,index]
        error=float(np.linalg.norm(v-original@v-value*v)/np.linalg.norm(v));margin=max(0,1-abs(value))
        audits.append(dict(value_real=float(value.real),value_imag=float(value.imag),modulus=float(abs(value)),original_residual=error,resolved_candidate=bool(error<min(1e-5,margin))))
    row['candidates']=audits
    snapshot=root/('iteration-'+str(iteration)+'.npz')
    np.savez_compressed(snapshot,vectors=np.column_stack(vectors),mapped_vectors=np.column_stack(mapped),lgmres_v=np.column_stack([v for v,av in outer_vectors]),lgmres_Av=np.column_stack([av for v,av in outer_vectors]),state=state,inputs=inputs)
    row['snapshot']=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
    save();print(row,flush=True)
report['status']='measured';report['scope']='Four bounded inverse refinements of one saved approximate eigenvector. Recycled inverse solves keep their original stopping gates; candidate Ritz residuals are independently evaluated. This is not full dominant-spectrum coverage.';save()
