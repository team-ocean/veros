"""Saved-only feasibility screen for a coupled exponential mean-bank policy."""
import hashlib,json,time,traceback
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parent;SPEC=json.loads((ROOT/'native-finite-energy-coupled-rate-saved-v2-specification.json').read_text());START=time.perf_counter();report=dict(status='running',model_calls=0,AD_calls=0,GPU_calls=0,starts=[])
def checked(item):
 p=Path(item['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p);return p
def matrix(k,h,d,dt):
 a=np.eye(len(h))
 for i in range(len(h)-1):
  c=dt*k[i]/d[i];a[i,i]+=c/h[i];a[i,i+1]-=c/h[i];a[i+1,i]-=c/h[i+1];a[i+1,i+1]+=c/h[i+1]
 return a
try:
 for item in SPEC['sources']:checked(item)
 checked(SPEC['proposal'])
 primal_ver=json.loads(checked(SPEC['primal_verification']).read_text());assert primal_ver['status']=='passed'
 primal=json.loads(checked(primal_ver['parent']).read_text());run=next(x for x in primal['runs'] if x['label']=='limited-1')
 recovery=json.loads(checked(SPEC['temporal_recovery']).read_text());assert recovery['status']=='verified' and recovery['temporal_gates']['passed']
 fine=recovery['levels'][-1]['allocation'];settings=run['settings'];assert settings['eq_of_state_type']==1 and not settings['enable_partial_cells']
 with np.load(checked(run['initial']),allow_pickle=False) as a,np.load(checked(run['endpoint']),allow_pickle=False) as b:
  t0,t1=int(a['tau']),int(b['tau']);h=a['dzt'].copy();distance=a['dzw'].copy();dt=float(settings['dt_tracer']);assert dt==3600
  assert not np.any(a['u']) and not np.any(a['v'])
  for name in ('temp','salt','tke'):
   x=a[name][2:4,2:4,:,t0];assert np.all(x==x[0,0])
  oldT=a['temp'][2,2,:,t0].copy();oldS=a['salt'][2,2,:,t0].copy();E=a['tke'][2,2,:,t0].copy()
  nominal=(b['kappaM']/b['Prandtlnumber'])[2,2].copy();gamma=(settings['c_eps']*b['sqrttke']/b['mxl'])[2,2].copy()
  assert np.all(E>0) and np.all(nominal>=0) and np.all(gamma>=0)
  factor=np.divide(b['kappaH'][2,2],nominal,out=np.zeros_like(nominal),where=nominal>0)
  old_matrix=matrix(b['kappaH'][2,2],h,distance,dt)
  for name,old in (('temp',oldT),('salt',oldS)):
   actual=b[name][2,2,:,t1];assert np.allclose(old_matrix@actual,old,rtol=1e-12,atol=1e-11)
  buoyancy=settings['grav']*1024./settings['rho_0']*(1.67e-4*np.diff(b['temp'][2,2,:,t1])-0.78e-3*np.diff(b['salt'][2,2,:,t1]))/distance[:-1]
  assert np.allclose(buoyancy,b['Nsqr'][2,2,:-1,t1],rtol=1e-11,atol=1e-14)
  area=a['area_t'][2:4,2:4];assert np.all(area==area[0,0]);width=distance.copy();width[-1]/=2;volume=float(settings['rho_0'])*float(area.sum())*width
  def evaluate(f):
   coeff=nominal.copy();coeff[:-1]*=f
   T=np.linalg.solve(matrix(coeff,h,distance,dt),oldT);S=np.linalg.solve(matrix(coeff,h,distance,dt),oldS)
   N=settings['grav']*1024./settings['rho_0']*(1.67e-4*np.diff(T)-0.78e-3*np.diff(S))/distance[:-1]
   q=dt*(gamma[:-1]+nominal[:-1]*N/E[:-1]);assert np.all(q>=0)
   phi=np.ones_like(q);np.divide(-np.expm1(-q),q,out=phi,where=q!=0)
   return f-phi,T,S,N,q
  roots=[]
  for seed in (0.05,0.3,0.7,0.95):
   result=least_squares(lambda f:evaluate(f)[0],np.full(3,seed),bounds=(np.full(3,1e-12),np.ones(3)),xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=300)
   residual,T,S,N,q=evaluate(result.x);row=dict(seed=seed,success=bool(result.success),evaluations=int(result.nfev),root=result.x.tolist(),maximum_residual=float(np.max(abs(residual))),minimum_buoyancy=float(np.min(N)))
   report['starts'].append(row);assert result.success and np.max(abs(residual))<=1e-10 and np.all(N>=0);roots.append(result.x)
  max_spread=max(float(np.max(abs(r-roots[0]))) for r in roots);assert max_spread<=1e-9
  f=roots[0];residual,T,S,N,q=evaluate(f)
  bank=E.copy();bank[:-1]*=np.exp(-q);bank[-1]*=np.exp(-dt*gamma[-1])
  heat=E-bank;work=np.zeros_like(E);work[:-1]=dt*nominal[:-1]*f*N;heat[:-1]-=work[:-1]
  assert np.all(bank>=0) and np.all(heat>=0) and np.all(work>=0)
  balance=np.max(abs(E-bank-heat-work));assert balance<=1e-12*np.max(E)
  work_J=float(np.dot(work,volume));heat_J=float(np.dot(heat,volume));bank_J=float(np.dot(bank,volume));initial_J=float(np.dot(E,volume))
  dT,dS=T-oldT,S-oldS;pe_J=float(settings['grav']*1024.*np.sum((-1.67e-4*dT+0.78e-3*dS)*h*a['zt'])*area.sum())
  bound=float(recovery['preserved_hourly_allocation']['independent_recovery_bound_J']);assert abs(pe_J-work_J)<=bound
  report.update(status='measured',root_spread=max_spread,nominal_factor=factor.tolist(),old_bank=E.tolist(),frozen_gamma=gamma.tolist(),frozen_nominal_kappa=nominal.tolist(),
   allocation=dict(initial_bank_J=initial_J,work_J=work_J,heat_J=heat_J,remaining_bank_J=bank_J,independent_PE_J=pe_J,PE_recovery_bound_J=bound),
   fine_reference=fine,work_difference_fraction_of_initial_bank=abs(work_J-fine['actual_mixing_work_J'])/initial_J,
   heat_difference_fraction_of_initial_bank=abs(heat_J-fine['TKE_heat_J'])/initial_J,
   one_percent_work_screen=abs(work_J-fine['actual_mixing_work_J'])<=.01*initial_J,
   one_percent_heat_screen=abs(heat_J-fine['TKE_heat_J'])<=.01*initial_J,
   decision='Saved homogeneous unsheared linear-EOS frozen-rate candidate only. Agreement of four starts does not prove global root uniqueness. The reference is the finest saved trajectory, not an exact solution. No native implementation, derivative, nonlinear-EOS, active-boundary or global adoption follows.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;out=ROOT/'native-finite-energy-coupled-rate-saved-v2.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ('status','one_percent_work_screen','one_percent_heat_screen','error')}),flush=True)
