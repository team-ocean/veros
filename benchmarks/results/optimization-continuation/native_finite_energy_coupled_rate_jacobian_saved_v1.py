"""Verify the saved coupled-rate local Jacobian with an independent wider solve."""
import ast,copy,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;SPEC=json.loads((ROOT/'native-finite-energy-coupled-rate-jacobian-saved-v1-specification.json').read_text());LD=np.longdouble;START=time.perf_counter();report=dict(status='running',checks=0,model_calls=0,AD_calls=0,GPU_calls=0)
def checked(item):
 p=Path(item['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'];return p
def check(x,name):
 report['checks']+=1;assert bool(x),name
try:
 parent=json.loads(checked(SPEC['parent']).read_text());check(parent['status']=='measured','measured local Jacobian')
 reference=json.loads(checked(SPEC['independent_solver_verification']).read_text());check(reference['status']=='verified_completed_slice','verified independent column solve');source=checked(reference['producer'])
 nodes=[copy.deepcopy(n) for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'matrix','solve'}];check(len(nodes)==2,'independent solver source');scope=dict(np=np,LD=LD);exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(source),'exec'),scope)
 pv=json.loads(checked(SPEC['primal_verification']).read_text());primal=json.loads(checked(pv['parent']).read_text());run=next(x for x in primal['runs'] if x['label']=='limited-1');settings=run['settings'];dt=LD(settings['dt_tracer'])
 with np.load(checked(run['initial']),allow_pickle=False) as a,np.load(checked(run['endpoint']),allow_pickle=False) as b:
  tau=int(a['tau']);T0=a['temp'][2,2,:,tau].astype(LD);S0=a['salt'][2,2,:,tau].astype(LD);E=a['tke'][2,2,:-1,tau].astype(LD);h=a['dzt'].astype(LD);d=a['dzw'].astype(LD);k=(b['kappaM']/b['Prandtlnumber'])[2,2].astype(LD);gamma=(settings['c_eps']*b['sqrttke']/b['mxl'])[2,2,:-1].astype(LD);root=np.asarray(parent['root'],dtype=LD);c=LD(settings['grav'])*LD(1024)/LD(settings['rho_0'])
  def residual(f):
   kk=k.copy();kk[:-1]*=f;A=scope['matrix'](kk,h,d,dt);T=scope['solve'](A,T0);S=scope['solve'](A,S0);N=c*(LD('0.000167')*np.diff(T)-LD('0.00078')*np.diff(S))/d[:-1];q=dt*(gamma+k[:-1]*N/E);return f+np.expm1(-q)/q
  hstep=LD('0.000003');eye=np.eye(3,dtype=LD);fd=np.column_stack([(residual(root+hstep*eye[j])-residual(root-hstep*eye[j]))/(2*hstep) for j in range(3)])
  check(np.max(abs(residual(root)))<LD('1e-10'),'root residual');error=float(np.max(abs(fd-np.asarray(parent['jacobian'],dtype=LD))));check(error<=1e-8,'independent wider Jacobian difference')
  singular=np.linalg.svd(np.asarray(fd,dtype=float),compute_uv=False);check(singular[-1]>1e-8,'local nonsingularity');check(abs(singular[-1]-parent['singular_values'][-1])<1e-8,'reported smallest singular value')
 report.update(status='verified',parent=SPEC['parent'],independent_maximum_error=error,minimum_singular_value=float(singular[-1]),decision='Independent longdouble finite differences and pivoted column solves verify local nonsingularity at this saved root. This is not global uniqueness or a native JAX derivative or adoption claim.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;out=ROOT/'native-finite-energy-coupled-rate-jacobian-saved-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ('status','checks','error')}),flush=True)
