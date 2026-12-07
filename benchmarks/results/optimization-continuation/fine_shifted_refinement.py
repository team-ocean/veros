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

root = Path('benchmarks/results/optimization-continuation/fine-shifted-refinement')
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
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, lgmres

extraction_parent=Path(__file__).parent/'fine-inverse-image-extraction.json'
extraction=json.loads(extraction_parent.read_text())
best=min(extraction['candidates'],key=lambda r:r['inferred_original_residual'])
reference=extraction['parent_snapshot']
snapshot=Path(reference['path'])
assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==reference['sha256']
with np.load(snapshot) as data:
    q,h=data['basis'],data['hessenberg']
    assert np.array_equal(data['state'],state) and np.array_equal(data['inputs'],inputs)
m=q.shape[1]-1
y=q@h[:m+1,:m]
u,s,vt=np.linalg.svd(y,full_matrices=False)
keep=s>s[0]*1e-10
u=u[:,keep]
au=(y-q[:,:m])@vt.T[:,keep]/s[keep]
projected=u.T@au
gram=au.T@au
value=complex(best['value_real'],best['value_imag'])
for _ in range(8):
    loss=gram-value*projected.T-value.conjugate()*projected+abs(value)**2*np.eye(u.shape[1])
    _,rotation=eigh(loss,subset_by_index=(0,0))
    c=rotation[:,0]
    value=np.vdot(c,projected@c)/np.vdot(c,c)
vector=u@c
vector/=np.linalg.norm(vector)
original=engine.operator(state,inputs)
mapped=vector-original@vector
value=np.vdot(vector,mapped)
initial_residual=float(np.linalg.norm(mapped-value*vector))
shift=value
report.update(
    extraction_parent=dict(path=str(extraction_parent),sha256=hashlib.sha256(extraction_parent.read_bytes()).hexdigest()),
    initial_candidate=dict(value_real=float(value.real),value_imag=float(value.imag),original_residual=initial_residual),
    scope='Two fixed-complex-shift inverse refinements of one saved candidate. Polynomial identity verified independently; original shifted equations and eigenpairs checked without changing gates. A resolved single mode does not certify dominant-spectrum coverage.',
    iterations=[],
)
save()
zeros=jnp.zeros_like(inputs)
power=16
@jax.jit
def polynomial(v):
    def step(index, values):
        current,total=values
        ar=adapter.equilibrium_product(state,inputs,current.real,zeros)[0]
        ai=adapter.equilibrium_product(state,inputs,current.imag,zeros)[0]
        return (ar+1j*ai)/shift,total+current/shift
    return jax.lax.fori_loop(0,power,step,(v,jnp.zeros_like(v)))

powered,total=jax.block_until_ready(polynomial(jnp.asarray(vector)))
expected,expected_total=vector.copy(),np.zeros_like(vector)
for _ in range(power):
    expected_total+=expected/shift
    expected=(expected-original@expected)/shift
parity=dict(powered=float(np.linalg.norm(powered-expected)/np.linalg.norm(expected)),
            summed=float(np.linalg.norm(total-expected_total)/np.linalg.norm(expected_total)))
assert max(parity.values())<1e-10
report['polynomial_parity']=parity
save()
outer_vectors=[]
for iteration in range(1,3):
    begin=time.perf_counter()
    calls=[0]
    def apply(v):
        calls[0]+=1
        return v-np.asarray(polynomial(jnp.asarray(v))[0])
    operator=LinearOperator((state.size,state.size),matvec=apply,dtype=np.complex128)
    rhs=np.asarray(polynomial(jnp.asarray(vector))[1])
    solution,info=lgmres(operator,rhs,rtol=1e-9,atol=0,inner_m=50,outer_k=20,maxiter=12,outer_v=outer_vectors)
    error=float(np.max(abs((shift-1)*solution+original@solution-vector))/np.max(abs(vector)))
    row=dict(iteration=iteration,inner_info=int(info),inner_original_residual=error,
             operator_calls=calls[0],seconds=time.perf_counter()-begin)
    report['iterations'].append(row)
    save()
    if info!=0 or not np.isfinite(error) or error>=1e-5:
        report['stopping']='unresolved_shifted_equation'
        break
    vector=solution/np.linalg.norm(solution)
    mapped=vector-original@vector
    value=np.vdot(vector,mapped)
    residual=float(np.linalg.norm(mapped-value*vector))
    row['candidate']=dict(value_real=float(value.real),value_imag=float(value.imag),modulus=float(abs(value)),
                          original_residual=residual,resolved=bool(residual<min(1e-5,abs(1-abs(value)))))
    target=root/f'candidate-{iteration}.npz'
    np.savez_compressed(target,vector=vector,mapped_vector=mapped,state=state,inputs=inputs)
    row['snapshot']=dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    save()
    print(row,flush=True)
    if row['candidate']['resolved']:
        report['stopping']='resolved_single_candidate'
        break
else:report['stopping']='bounded_refinement_limit'
report['status']='measured'
save()

