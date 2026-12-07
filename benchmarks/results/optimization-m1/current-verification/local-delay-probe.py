from pathlib import Path
import time, hashlib
from benchmarks.ad_demos.baseline import configure
configure()
import jax,jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
config=dict(setup='global_4deg',physics='default',mode='acceptance',steps=1,spinup_steps=360,neutral_policy='nonstable',ram_checkpoints=16,disk_checkpoints=0)
root=Path('benchmarks/results/optimization-m1/current-verification');path=root/'local-overturning-delay.json';start=time.perf_counter()
report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=str(root/'local-delay-probe.py'),probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),measurements=[])
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save();ocean=ResearchOcean(config,CASES['perturbation_local']);response=Response(ocean,(2,3,6,7),config);provider=response.finite_provider();provider.activate('tangent');point=jnp.zeros(4);direction=jnp.arange(1,5,dtype=point.dtype);direction/=jnp.linalg.norm(direction)
for phase in (0,90,180,270):
 _,(dc,dp)=jax.jvp(lambda z:provider.controls(z,phase,0),(point,),(direction,));base,p=provider.controls(point,phase,0)
 # Include large finite controls as a check of the structural one-step result.
 pairs=[(e,*provider.controls(point+e*direction,phase,0),*provider.controls(point-e*direction,phase,0)) for e in (1.,.01,1e-4)]
 for step in (1,2):
  _,dc=provider.tangent_step(base,p,dc,dp);base,_=ocean.prepared.step(base,parameters=p)
  value,jvp=jax.jvp(ocean.observe,(base,),(dc,));row=dict(phase_days=phase,step=step,baseline_amoc=float(value[ocean.amoc_index]),amoc_jvp=float(jvp[ocean.amoc_index]),finite_differences=[])
  updated=[]
  for e,plus,pp,minus,pm in pairs:
   plus,_=ocean.prepared.step(plus,parameters=pp);minus,_=ocean.prepared.step(minus,parameters=pm)
   for c in (base,plus,minus):ocean.prepared.check_status(c)
   pv,mv=ocean.observe(plus),ocean.observe(minus);row['finite_differences'].append(dict(epsilon=e,plus_amoc=float(pv[ocean.amoc_index]),minus_amoc=float(mv[ocean.amoc_index]),amoc_derivative=float((pv[ocean.amoc_index]-mv[ocean.amoc_index])/(2*e))))
   updated.append((e,plus,pp,minus,pm))
  pairs=updated;report['measurements'].append(row);save();print(phase,step,row['amoc_jvp'],[r['amoc_derivative'] for r in row['finite_differences']],flush=True)
report['checks']=[dict(name='one-step flux-control AMOC derivative is zero',passed=all(r['amoc_jvp']==0 and all(v['plus_amoc']==v['minus_amoc']==r['baseline_amoc'] for v in r['finite_differences']) for r in report['measurements'] if r['step']==1)),dict(name='flux effect appears at the second step',passed=all(abs(r['amoc_jvp'])>1e-10 and any(np.isclose(v['amoc_derivative'],r['amoc_jvp'],rtol=2e-3,atol=1e-8) for v in r['finite_differences']) for r in report['measurements'] if r['step']==2))]
report['status']='passed' if all(c['passed'] for c in report['checks']) else 'failed';save()
