from pathlib import Path
import json,hashlib,time
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure()
import jax
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from veros.adjustment import ImplicitResponse

root=Path('benchmarks/results/optimization-m2/fine-equilibrium-warm-investigation')
parent=root/'warm.json';previous=json.loads(parent.read_text());snapshot=Path(previous['solves'][0]['snapshot']['path'])
with np.load(snapshot) as data:state=data['state'];inputs=data['inputs']
config=dict(previous['config'],artifact_directory=str(root/'products-reference'))
path=root/'products.json';start=time.perf_counter()
report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_report=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),state_snapshot=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()))
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save();engines=[]
def capture(self,u):
 assert np.array_equal(np.asarray(u),inputs),'Reconstructed fine inputs differ'
 engines.append(self)
 raise RuntimeError('Fine engine captured for saved-state products')
ImplicitResponse.solve=capture
ocean=ResearchOcean(config,CASES['closure_equilibrium'])
reference=ocean.prepared.reference_tracer_tendencies(ocean.initial,n_states=8,seed=31,refinement=2,projection='conservative',withheld_seed=47)
try:reference['response_target']('equilibrium',steps=1,heldout=True)
except Exception:assert len(engines)==1
engine=engines[0];adapter=engine.mapping.__self__;mapped=np.asarray(engine.mapping(state,inputs));residual=state-mapped
report['saved_residual']=float(np.max(abs(residual)));report['input_equality']=True
step,error,info=engine.linear_solve(state,inputs,-residual,strict=False,linear_tolerance=1e-5)
report['newton_linear_solve']=dict(residual=error,info=info,step_norm=float(np.linalg.norm(step)))
report['newton_trials']=[]
for power in range(12):
 trial=state+2.**(-power)*step
 r=trial-np.asarray(engine.mapping(trial,inputs))
 report['newton_trials'].append(dict(factor=2.**(-power),residual=float(np.max(abs(r)))))
save()
direction=1e-3*np.sin(np.arange(state.size)+1)
product=np.asarray(engine.product(state,inputs,direction,np.zeros_like(inputs)))
report['samples']=[]
for epsilon in (1e-2,1e-3,1e-4,1e-5):
 fd=(np.asarray(engine.mapping(state+epsilon*direction,inputs))-np.asarray(engine.mapping(state-epsilon*direction,inputs)))/(2*epsilon)
 fields=[];offset=0
 for name,indices,scale in adapter.state.fields:
  a=product[offset:offset+indices.size];b=fd[offset:offset+indices.size]
  fields.append(dict(name=name,relative_error=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30)),max_error=float(np.max(abs(a-b),initial=0))))
  offset+=indices.size
 report['samples'].append(dict(epsilon=epsilon,relative_error=float(np.linalg.norm(product-fd)/np.linalg.norm(product)),fields=fields))
 save()
report['status']='measured';save()
