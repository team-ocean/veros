"""Saved-only local Jacobian check for the coupled frozen-rate energy root."""
import hashlib,json,time,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;SPEC=json.loads((ROOT/'native-finite-energy-coupled-rate-jacobian-v1-specification.json').read_text());START=time.perf_counter();report=dict(status='running',model_calls=0,AD_calls=0,GPU_calls=0)
def checked(item):
 p=Path(item['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'];return p
def matrix(k,h,d,dt):
 a=np.eye(len(h))
 for i in range(len(h)-1):
  c=dt*k[i]/d[i];a[i,i]+=c/h[i];a[i,i+1]-=c/h[i];a[i+1,i]-=c/h[i+1];a[i+1,i+1]+=c/h[i+1]
 return a
try:
 verification=json.loads(checked(SPEC['root_verification']).read_text());assert verification['status']=='verified'
 measured=json.loads(checked(verification['parent']).read_text());primal_ver=json.loads(checked(SPEC['primal_verification']).read_text());primal=json.loads(checked(primal_ver['parent']).read_text());run=next(x for x in primal['runs'] if x['label']=='limited-1');settings=run['settings'];dt=float(settings['dt_tracer'])
 with np.load(checked(run['initial']),allow_pickle=False) as a,np.load(checked(run['endpoint']),allow_pickle=False) as b:
  tau=int(a['tau']);T0=a['temp'][2,2,:,tau];S0=a['salt'][2,2,:,tau];E=a['tke'][2,2,:-1,tau];h=a['dzt'];distance=a['dzw'];nominal=(b['kappaM']/b['Prandtlnumber'])[2,2];gamma=(settings['c_eps']*b['sqrttke']/b['mxl'])[2,2,:-1];factor=np.asarray(measured['starts'][0]['root']);coeff=settings['grav']*1024/settings['rho_0'];
  def evaluate(f,derivative=False):
   k=nominal.copy();k[:-1]*=f;A=matrix(k,h,distance,dt);T=np.linalg.solve(A,T0);S=np.linalg.solve(A,S0);N=coeff*(1.67e-4*np.diff(T)-0.78e-3*np.diff(S))/distance[:-1];q=dt*(gamma+nominal[:-1]*N/E);assert np.all(q>0)
   phi=-np.expm1(-q)/q;res=f-phi
   if not derivative:return res
   dN=np.empty((3,3))
   for j in range(3):
    unit=np.zeros_like(nominal);unit[j]=nominal[j];dA=matrix(unit,h,distance,dt)-np.eye(4)
    dT=np.linalg.solve(A,-dA@T);dS=np.linalg.solve(A,-dA@S)
    dN[:,j]=coeff*(1.67e-4*np.diff(dT)-0.78e-3*np.diff(dS))/distance[:-1]
   phi_prime=(np.exp(-q)*(q+1)-1)/(q*q)
   return res,np.eye(3)-(phi_prime*dt*nominal[:-1]/E)[:,None]*dN
  residual,jac=evaluate(factor,True);epsilon=1e-5;fd=np.column_stack([(evaluate(factor+epsilon*np.eye(3)[j])-evaluate(factor-epsilon*np.eye(3)[j]))/(2*epsilon) for j in range(3)])
  error=float(np.max(abs(fd-jac)));singular=np.linalg.svd(jac,compute_uv=False);contraction=float(np.linalg.norm(np.eye(3)-jac,ord=np.inf))
  assert np.max(abs(residual))<=1e-10 and error<=1e-8 and singular[-1]>1e-8
  report.update(status='measured',root=factor.tolist(),jacobian=jac.tolist(),finite_difference_error=error,singular_values=singular.tolist(),local_fixed_point_infinity_norm=contraction,
   decision='The independently derived implicit-tracer Jacobian is finite and locally nonsingular at the saved root. This is local algebraic evidence only: it does not prove global uniqueness, validate native JAX products or adopt the experimental policy.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;out=ROOT/'native-finite-energy-coupled-rate-jacobian-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ('status','finite_difference_error','local_fixed_point_infinity_norm','error')}),flush=True)
