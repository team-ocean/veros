"""Saved-field decomposition of buoyancy-slope errors at original Taylor radii."""
from pathlib import Path
import ast,hashlib,json,time,signal,resource
import numpy as np
START=time.perf_counter();signal.alarm(60);LD=np.longdouble
W=Path('/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in');B=Path('/home/dion/codes/veros/benchmarks/results/optimization-continuation');SP=W/'work/prefix-candidate-buoyancy-roundoff-v1-specification.json';OUT=W/'outputs/prefix-candidate-buoyancy-roundoff-v1.json';assert not OUT.exists()
def ref(p):
 p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(x):
 assert ref(x['path'])==x,x['path'];return Path(x['path'])
def read(x):
 with np.load(checked(x),allow_pickle=False) as z:return {n:z[n] for n in z.files}
spec=json.loads(SP.read_text());checked(spec['producer']);raw=json.loads(checked(spec['raw']).read_text());constants={}
for node in ast.parse(checked(spec['eos']).read_text()).body:
 if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),'frozenEOS','eval'),{},constants)
g=LD(raw['settings']['grav']);bt=LD(constants['betaT']);bs=LD(constants['betaS']);base=read(raw['baseline']['initial']);tau=int(base['tau']);assert np.all(base['salt'][2:4,2:4,:,tau]==35) and np.all(base['forc_salt_surface']==0);results=[];product=raw['streamed_products'][2]
for radius in [.001,.0003]:
 fd={sign:next(x for x in raw['FD_trajectories'] if x['direction']==2 and x['epsilon']==radius and x['sign']==sign) for sign in (-1,1)};timeline=[];maximum_salt_drift=0.
 for step,item in enumerate(raw['baseline']['states']):
  b=read(item);p=read(fd[1]['states'][step]);m=read(fd[-1]['states'][step]);d=read(product['steps'][step]['tangent']);tau=int(b['tau']);sl=(slice(2,4),slice(2,4),slice(None),tau);fdT=(p['temp'][sl].astype(LD)-m['temp'][sl].astype(LD))/(2*LD(radius));fdS=(p['salt'][sl].astype(LD)-m['salt'][sl].astype(LD))/(2*LD(radius));eT=fdT-d['temp'][sl].astype(LD);eS=fdS-d['salt'][sl].astype(LD);spacing=b['dzw'][:3].astype(LD);thermal=g*bt*np.diff(eT,axis=-1)/spacing;saline=-g*bs*np.diff(eS,axis=-1)/spacing;ns=(slice(2,4),slice(2,4),slice(0,3),tau);error=(p['Nsqr'][ns].astype(LD)-m['Nsqr'][ns].astype(LD))/(2*LD(radius))-d['Nsqr'][ns].astype(LD);eos=error-thermal-saline;norm=np.linalg.norm(error);denom=np.sum(error**2);project=lambda v:float(np.sum(error*v)/denom) if denom else None
  drift=max(float(np.max(abs(z['salt'][sl]-35))) for z in (b,p,m));maximum_salt_drift=max(maximum_salt_drift,drift);timeline.append(dict(step=step+1,time=float(b['time']),Nsqr_central_slope_error_norm=float(norm),thermal_error_norm=float(np.linalg.norm(thermal)),salinity_error_norm=float(np.linalg.norm(saline)),EOS_arithmetic_remainder_norm=float(np.linalg.norm(eos)),signed_error_projections=dict(thermal=project(thermal),salinity=project(saline),EOS_arithmetic=project(eos)),maximum_salt_constant_drift=drift))
 results.append(dict(epsilon=radius,maximum_salt_constant_drift=maximum_salt_drift,timeline=timeline))
result=dict(status='verified',radii=results,native_steps=0,AD_calls=0,repository_mutations=0,interpretation='Algebraic decomposition of observed Nsqr central-slope error into tracer-field and EOS-evaluation components using the frozen linearEOS. Signed projections can cancel and do not establish causal attribution. Constant salinity with zero forcing is an analytic invariant of this homogeneous tile; measured drift is numerical. Original Taylor failure remains.',producer=ref(__file__),specification=ref(SP),seconds=time.perf_counter()-START,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024);OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps([dict(epsilon=r['epsilon'],maximum_salt_drift=r['maximum_salt_constant_drift'],final=r['timeline'][-1]) for r in results]));print(json.dumps(dict(seconds=result['seconds'],peak_rss_mib=result['peak_rss_mib'])))
