from pathlib import Path
import time,hashlib
from benchmarks.ad_demos.baseline import configure
configure()
import jax,jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from veros.ocean_response import OceanMap,canonical
root=Path('benchmarks/results/optimization-m2/operator-profile');path=root/'profile.json';start=time.perf_counter()
config=dict(setup='adjusted_basin',physics='fixed',mode='study',steps=None,spinup_steps=0,neutral_policy='nonstable',device='cpu')
report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save();ocean=ResearchOcean(config,CASES['sensitivity_equilibrium']);carry,parameters=ocean.controls(jnp.zeros(16));adapter=OceanMap(ocean.prepared,parameters,ocean.observe,period_steps=1,ram_checkpoints=64)
inputs=np.asarray(adapter.inputs.pack((canonical(ocean.prepared,carry),parameters)))
source=Path('benchmarks/results/optimization-m2/native-tests/root-cache/root-0-0.npz')
with np.load(source) as data:
 report['saved_input_equality']=bool(np.array_equal(data['inputs'],inputs));assert report['saved_input_equality'];state=data['state']
assert state.size==adapter.state.size
report['root_snapshot']=dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest());report['state_dimension']=state.size;report['full_state_residual']=float(np.max(abs(adapter.mapping(state,inputs)-state)))
direction=1e-3*np.sin(np.arange(state.size)+1);du=np.zeros_like(inputs)
def combined(x,u,dx,du):
 (initial,parameters),(dc,dp)=jax.jvp(adapter.construct,(x,u),(dx,du));initial,parameters=adapter.construct(x,u)
 _,tangent=adapter.step_product(initial,parameters,dc,dp);final,_=adapter.prepared.step(initial,parameters=parameters)
 result=jax.jvp(adapter.pack_final,(final,initial),(tangent,dc))[1]
 return result,final.failure_code,final.failed_iteration
compiled=jax.jit(combined)
reference=adapter.product(state,inputs,direction,du);jax.block_until_ready(reference)
begin=time.perf_counter();product,code,iteration=compiled(state,inputs,direction,du);jax.block_until_ready(product);report['compile_seconds']=time.perf_counter()-begin
report['status_code']=int(code);report['product_max_error']=float(np.max(abs(np.asarray(product)-np.asarray(reference))));report['product_relative_error']=float(np.linalg.norm(product-reference)/np.linalg.norm(reference));save()
count=1000
begin=time.perf_counter()
for _ in range(count):reference=adapter.product(state,inputs,direction,du);jax.block_until_ready(reference)
report['per_step_product_seconds']=time.perf_counter()-begin;save()
begin=time.perf_counter()
for _ in range(count):product,code,iteration=compiled(state,inputs,direction,du);jax.block_until_ready(product)
report['compiled_product_seconds']=time.perf_counter()-begin;report['repeated_products']=count;report['speedup']=report['per_step_product_seconds']/report['compiled_product_seconds']
epsilon=1e-3;fd=(adapter.mapping(state+epsilon*direction,inputs)-adapter.mapping(state-epsilon*direction,inputs))/(2*epsilon);seed=np.cos(np.arange(state.size)+1);report['finite_difference_contraction']=float(seed@fd);report['compiled_contraction']=float(seed@np.asarray(product));report['finite_difference_agreement']=bool(np.isclose(report['finite_difference_contraction'],report['compiled_contraction'],rtol=2e-3,atol=1e-8))
report['status']='passed' if report['status_code']==0 and report['product_relative_error']<1e-10 and report['finite_difference_agreement'] else 'failed';save();print({k:v for k,v in report.items() if k not in ('provenance',)},flush=True)
