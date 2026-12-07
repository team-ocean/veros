"""Saved thermocline conditioning diagnostics for failed physical-work Taylor rays."""
from pathlib import Path
import json,hashlib,time,signal,resource
import numpy as np
START=time.perf_counter();signal.alarm(60);LD=np.longdouble
W=Path('/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in');B=Path('/home/dion/codes/veros/benchmarks/results/optimization-continuation');SP=W/'work/prefix-candidate-quantization-v1-specification.json';OUT=W/'outputs/prefix-candidate-quantization-v1.json';assert not OUT.exists()
def ref(p):
 p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(x):
 assert ref(x['path'])==x,x['path'];return Path(x['path'])
def read(x):
 with np.load(checked(x),allow_pickle=False) as z:return {n:z[n] for n in z.files}
spec=json.loads(SP.read_text());checked(spec['producer']);raw=json.loads(checked(spec['raw']).read_text());proof=json.loads(checked(spec['proof']).read_text());assert proof['status']=='verified' and not proof['candidate_positive_Taylor_gate_passed'];products=raw['streamed_products'][2];result=dict(status='verified',native_steps=0,AD_calls=0,repository_mutations=0,radii=[])
for radius in [.001,.0003]:
 rows={sign:next(x for x in raw['FD_trajectories'] if x['direction']==2 and x['epsilon']==radius and x['sign']==sign) for sign in [-1,1]};timeline=[];first_even=None
 for step,item in enumerate(raw['baseline']['states']):
  b=read(item);p=read(rows[1]['states'][step]);m=read(rows[-1]['states'][step]);d=read(products['steps'][step]['tangent']);tau=int(b['tau']);sl=(slice(2,4),slice(2,4),slice(1,4),tau);x=b['temp'][sl];dx=d['temp'][sl].astype(LD);fd=(p['temp'][sl].astype(LD)-m['temp'][sl].astype(LD))/(2*LD(radius));even=.5*(p['temp'][sl].astype(LD)+m['temp'][sl].astype(LD))-x.astype(LD);ulp=np.spacing(abs(x)).astype(LD);units=abs(LD(radius)*dx)/ulp;valid=abs(dx)>LD('1e-20');error=float(np.linalg.norm(fd-dx)/np.linalg.norm(dx)) if np.linalg.norm(dx)>0 else None;even_ulps=even/ulp
  if first_even is None and np.any(even!=0):first_even=step+1
  ns=(slice(2,4),slice(2,4),slice(0,3),tau);dn=d['Nsqr'][ns].astype(LD);nfd=(p['Nsqr'][ns].astype(LD)-m['Nsqr'][ns].astype(LD))/(2*LD(radius));nerror=float(np.linalg.norm(nfd-dn)/np.linalg.norm(dn)) if np.linalg.norm(dn)>0 else None
  timeline.append(dict(step=step+1,time=float(b['time']),minimum_thermocline_signal_ULPs=float(np.min(units[valid])) if np.any(valid) else None,maximum_thermocline_signal_ULPs=float(np.max(units[valid])) if np.any(valid) else None,relative_temperature_central_slope_error=error,relative_internal_Nsqr_central_slope_error=nerror,maximum_even_temperature_residual_ULPs=float(np.max(abs(even_ulps))),even_temperature_norm=float(np.linalg.norm(even))))
 result['radii'].append(dict(epsilon=radius,first_nonzero_thermocline_even_residual_step=first_even,timeline=timeline))
result.update(interpretation='Thermocline signal measured in binary64ULPs and observed central-slope errors are conditioning diagnostics only. A nonzero even response at floating-point resolution does not by itself distinguish rounding from true curvature or certify an error bound. Original Taylor>=1.8gate remains failed.',producer=ref(__file__),specification=ref(SP),seconds=time.perf_counter()-START,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024);OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps([{k:v for k,v in r.items() if k!='timeline'}|dict(final=r['timeline'][-1]) for r in result['radii']]));print(json.dumps(dict(seconds=result['seconds'],peak_rss_mib=result['peak_rss_mib'])))
