"""Independently verify native coupled-rate products and saved physical endpoints."""
import ast,copy,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;SPEC=json.loads((ROOT/'native-finite-energy-coupled-derivatives-saved-v1-specification.json').read_text());LD=np.longdouble;START=time.perf_counter();report=dict(status='running',checks=0,physical_endpoints=0,model_calls=0,AD_calls=0,GPU_calls=0)
def checked(item):
 p=Path(item['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p);return p
def check(value,name):
 report['checks']+=1;assert bool(value),name
try:
 parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(SPEC['primary_spec']).read_text());check(parent['status']=='measured' and parent['native_evaluations']==12 and parent['AD_calls']==3,'complete candidate products');checked(primary['policy'])
 native_primal=json.loads(checked(primary['primal_verification']).read_text());check(native_primal['status']=='verified','verified primal prerequisite')
 solver_audit=json.loads(checked(SPEC['independent_solver_verification']).read_text());check(solver_audit['status']=='verified_completed_slice','independent solver prerequisite');source=checked(solver_audit['producer']);nodes=[copy.deepcopy(n) for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'matrix','solve'}];check(len(nodes)==2,'independent dense solver');scope=dict(np=np,LD=LD);exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(source),'exec'),scope)
 settings=parent['settings'];dt=LD(settings['dt_tracer']);rho=LD(settings['rho_0']);grav=LD(settings['grav']);
 def physical(input_item,endpoint_item):
  with np.load(checked(input_item),allow_pickle=False) as a,np.load(checked(endpoint_item),allow_pickle=False) as b:
   check(set(a.files)==set(b.files) and all(np.isfinite(b[n]).all() for n in b.files),'full finite native endpoint');t0,t1=int(a['tau']),int(b['tau']);check(float(b['time']-a['time'])==float(dt),'one-hour endpoint')
   h=a['dzt'].astype(LD);d=a['dzw'].astype(LD);E=a['tke'][2:4,2:4,:,t0].astype(LD);new=b['tke'][2:4,2:4,:,t1].astype(LD);nominal=(b['kappaM']/b['Prandtlnumber'])[2:4,2:4].astype(LD);k=b['kappaH'][2:4,2:4].astype(LD);f=k[...,:-1]/nominal[...,:-1]
   check(np.min(new)>=0 and np.all((f>0)&(f<1)),'positive banks and interior factors')
   for i in range(2):
    for j in range(2):
     A=scope['matrix'](k[i,j],h,d,dt)
     for name in ('temp','salt'):
      x=a[name][i+2,j+2,:,t0].astype(LD);y=b[name][i+2,j+2,:,t1].astype(LD);check(np.allclose(y,scope['solve'](A,x),rtol=1e-12,atol=1e-11),'independent implicit '+name)
   T=b['temp'][2:4,2:4,:,t1].astype(LD);S=b['salt'][2:4,2:4,:,t1].astype(LD);N=grav*LD(1024)/rho*(LD('0.000167')*np.diff(T,axis=-1)-LD('0.00078')*np.diff(S,axis=-1))/d[:-1];gamma=LD(settings['c_eps'])*b['sqrttke'][2:4,2:4].astype(LD)/b['mxl'][2:4,2:4].astype(LD);q=dt*(gamma[...,:-1]+nominal[...,:-1]*N/E[...,:-1]);phi=-np.expm1(-q)/q
   check(np.all(N>=0) and np.max(abs(f-phi))<=LD('1e-10'),'coupled root and stable stratification');work=np.zeros_like(E);work[...,:-1]=dt*k[...,:-1]*N;heat=dt*b['tke_diss'][2:4,2:4].astype(LD);check(np.max(abs(E-new-work-heat))/np.max(abs(E))<=500*np.finfo(float).eps,'per-W energy balance')
   width=d.copy();width[-1]/=2;wv=rho*a['area_t'][2:4,2:4,None].astype(LD)*width*a['maskW'][2:4,2:4];work_j=np.sum(work*wv,dtype=LD);area=a['area_t'][2:4,2:4,None].astype(LD);dT=T-a['temp'][2:4,2:4,:,t0].astype(LD);dS=S-a['salt'][2:4,2:4,:,t0].astype(LD);pe=grav*LD(1024)*np.sum((-LD('0.000167')*dT+LD('0.00078')*dS)*h*a['zt'].astype(LD)*area,dtype=LD)
   check(abs(pe-work_j)<=LD(SPEC['PE_recovery_bound_J']),'independent potential-energy work')
   for name in ('temp','salt'):
    x=a[name][2:4,2:4,:,t0].astype(LD);y=b[name][2:4,2:4,:,t1].astype(LD);weight=area*h;check(abs(np.sum((y-x)*weight,dtype=LD))<=LD('1e-12')*(abs(np.sum(x*weight,dtype=LD))+1),'conserved '+name)
   report['physical_endpoints']+=1
   return np.concatenate((np.asarray(T,dtype=float).ravel(),np.asarray(S-35,dtype=float).ravel(),np.asarray(new/LD('1e-6'),dtype=float).ravel(),np.asarray(f,dtype=float).ravel()))
 original_primal=json.loads(checked(native_primal['parent']).read_text())
 for field in ('initial','endpoint'):
  candidate=parent['baseline_input' if field=='initial' else 'baseline_endpoint']
  with np.load(checked(candidate),allow_pickle=False) as a,np.load(checked(original_primal[field]),allow_pickle=False) as b:
   check(set(a.files)==set(b.files) and all(np.array_equal(a[name],b[name]) for name in a.files),'exact verified primal '+field)
 baseline=physical(parent['baseline_input'],parent['baseline_endpoint'])
 with np.load(checked(parent['baseline_features']),allow_pickle=False) as a:check(np.allclose(baseline,a['values'],rtol=1e-12,atol=1e-11),'baseline feature reconstruction')
 columns=[]
 for i in range(2):
  product=next(x for x in parent['products'] if x['kind']=='JVP' and x['index']==i)
  with np.load(checked(product['arrays']),allow_pickle=False) as a:check(np.allclose(a['primal'],baseline,rtol=1e-10,atol=1e-9) and np.isfinite(a['tangent']).all(),'JVP replay');columns.append(a['tangent'].copy())
 jac=np.stack(columns,axis=1);product=next(x for x in parent['products'] if x['kind']=='VJP')
 with np.load(checked(product['arrays']),allow_pickle=False) as a:check(np.array_equal(a['jacobian'],jac) and np.allclose(a['gradient'],a['seed']@jac,rtol=1e-5,atol=1e-9),'complete transpose')
 for i in range(2):
  for epsilon in (1e-3,3e-4):
   pair=[]
   for sign in (1,-1):
    row=next(x for x in parent['evaluations'] if x['index']==i and x['epsilon']==epsilon and x['sign']==sign);values=physical(row['initial'],row['endpoint'])
    with np.load(checked(row['arrays']),allow_pickle=False) as a:check(np.allclose(values,a['features'],rtol=1e-12,atol=1e-11),'endpoint feature reconstruction')
    pair.append(values)
   fd=(pair[0]-pair[1])/(2*epsilon)
   for lo,hi in ((0,16),(16,32),(32,48),(48,60)):
    error=np.linalg.norm(fd[lo:hi]-jac[lo:hi,i]);norm=np.linalg.norm(jac[lo:hi,i]);check(error<=1e-8+.002*norm,'original group finite difference')
 check(report['physical_endpoints']==9,'all physical endpoints')
 guard=json.loads(checked(SPEC['parent_guard']).read_text())['resource_budget'];check(guard['seconds']<=primary['budget']['timeout_seconds'] and guard['sampled_peak_process_tree_mib']<=primary['budget']['process_memory_mib'],'resource guard')
 report.update(status='verified',parent=SPEC['parent'],decision='Two local native JVPs, complete VJP and original-scale finite differences pass with independent reconstruction of nine unsheared stable linear-EOS physical endpoints. V1 admission and V2 tdma-batching failures remain preserved. No global uniqueness, shear, transport, nonlinear-EOS or production-support claim follows.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;out=ROOT/'native-finite-energy-coupled-derivatives-saved-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ('status','checks','physical_endpoints','error')}),flush=True)
