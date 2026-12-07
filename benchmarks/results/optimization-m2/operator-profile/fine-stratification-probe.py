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
path=root/'stratification.json';start=time.perf_counter()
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
initial,_=adapter.construct(state,inputs)
nsqr=np.asarray(initial.variables.Nsqr[...,initial.variables.tau]);wet=np.asarray(initial.variables.maskW)>0
report['wet_stratification']=dict(minimum=float(nsqr[wet].min()),negative_faces=int(np.sum((nsqr<0)&wet)),near_neutral_faces=int(np.sum((abs(nsqr)<1e-12)&wet)))
report['status']='measured';save()
