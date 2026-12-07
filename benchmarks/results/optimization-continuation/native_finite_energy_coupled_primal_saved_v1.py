"""Independently reconstruct one native coupled-rate research step."""
import ast,copy,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;SPEC=json.loads((ROOT/'native-finite-energy-coupled-primal-saved-v1-specification.json').read_text());LD=np.longdouble;START=time.perf_counter();report=dict(status='running',checks=0,model_calls=0,AD_calls=0,GPU_calls=0)
def checked(item):
 p=Path(item['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p);return p
def check(value,name):
 report['checks']+=1;assert bool(value),name
try:
 parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(SPEC['primary_spec']).read_text());check(parent['status']=='measured' and parent['native_steps']==1 and parent['AD_calls']==0,'one completed native step')
 check(parent['policy']['helper']==primary['policy'],'candidate policy source');checked(primary['producer']);checked(primary['policy'])
 root_audit=json.loads(checked(primary['saved_root_verification']).read_text());check(root_audit['status']=='verified','verified saved candidate');expected=json.loads(checked(root_audit['parent']).read_text())
 jac_audit=json.loads(checked(primary['saved_jacobian_verification']).read_text());check(jac_audit['status']=='verified','verified local Jacobian')
 previous=json.loads(checked(primary['primal_reference_verification']).read_text());primal=json.loads(checked(previous['parent']).read_text());reference=next(x for x in primal['runs'] if x['label']=='limited-1');settings=reference['settings']
 independent=json.loads(checked(SPEC['independent_solver_verification']).read_text());check(independent['status']=='verified_completed_slice','independent native solver audit');source=checked(independent['producer']);nodes=[copy.deepcopy(n) for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'matrix','solve'}];check(len(nodes)==2,'independent dense solver source');scope=dict(np=np,LD=LD);exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(source),'exec'),scope)
 with np.load(checked(parent['initial']),allow_pickle=False) as a,np.load(checked(parent['endpoint']),allow_pickle=False) as b,np.load(checked(reference['initial']),allow_pickle=False) as original:
  check(set(a.files)==set(original.files)==set(b.files),'full native field schema')
  for name in a.files:check(np.array_equal(a[name],original[name]) and np.isfinite(b[name]).all(),'original input and finite endpoint '+name)
  t0,t1=int(a['tau']),int(b['tau']);dt=LD(settings['dt_tracer']);check(float(b['time']-a['time'])==float(dt)==3600.,'one-hour horizon')
  h=a['dzt'].astype(LD);d=a['dzw'].astype(LD);E=a['tke'][2:4,2:4,:,t0].astype(LD);new=b['tke'][2:4,2:4,:,t1].astype(LD);nominal=(b['kappaM']/b['Prandtlnumber'])[2:4,2:4].astype(LD);actual=b['kappaH'][2:4,2:4].astype(LD)
  factors=actual[...,:-1]/nominal[...,:-1];target=np.asarray(expected['starts'][0]['root'],dtype=LD);check(np.allclose(factors,target,rtol=1e-8,atol=1e-11),'independent saved factor')
  for i in range(2):
   for j in range(2):
    A=scope['matrix'](actual[i,j],h,d,dt)
    for name in ('temp','salt'):
     x=a[name][i+2,j+2,:,t0].astype(LD);y=b[name][i+2,j+2,:,t1].astype(LD);solution=scope['solve'](A,x)
     check(np.allclose(y,solution,rtol=1e-12,atol=1e-11),'independent implicit tracer '+name)
  T=b['temp'][2:4,2:4,:,t1].astype(LD);S=b['salt'][2:4,2:4,:,t1].astype(LD);N=LD(settings['grav'])*LD(1024)/LD(settings['rho_0'])*(LD('0.000167')*np.diff(T,axis=-1)-LD('0.00078')*np.diff(S,axis=-1))/d[:-1]
  check(np.allclose(N,b['Nsqr'][2:4,2:4,:-1,t1],rtol=1e-11,atol=1e-14),'independent buoyancy')
  gamma=LD(settings['c_eps'])*b['sqrttke'][2:4,2:4].astype(LD)/b['mxl'][2:4,2:4].astype(LD);q=dt*(gamma[...,:-1]+nominal[...,:-1]*N/E[...,:-1]);phi=-np.expm1(-q)/q
  check(np.max(abs(factors-phi))<=LD('1e-10'),'native coupled root residual')
  expected_new=E.copy();expected_new[...,:-1]*=np.exp(-q);expected_new[...,-1]*=np.exp(-dt*gamma[...,-1]);check(np.allclose(new,expected_new,rtol=1e-11,atol=1e-18),'exponential bank update')
  work=np.zeros_like(E);work[...,:-1]=dt*actual[...,:-1]*N;heat=dt*b['tke_diss'][2:4,2:4].astype(LD)
  check(np.max(abs(E-new-work-heat))/np.max(abs(E))<=500*np.finfo(float).eps,'independent per-W budget');check(np.min(new)>=0 and np.min(work)>=0 and np.min(heat)>=0,'nonnegative bank and sinks')
  width=d.copy();width[-1]/=2;wv=LD(settings['rho_0'])*a['area_t'][2:4,2:4,None].astype(LD)*width*a['maskW'][2:4,2:4];totals=dict(initial_bank_J=np.sum(E*wv,dtype=LD),work_J=np.sum(work*wv,dtype=LD),heat_J=np.sum(heat*wv,dtype=LD),remaining_bank_J=np.sum(new*wv,dtype=LD))
  for name,value in totals.items():check(abs(value-LD(expected['allocation'][name]))<=LD('1e-8')*totals['initial_bank_J'],'saved candidate allocation '+name)
  area=a['area_t'][2:4,2:4,None].astype(LD);dT=T-a['temp'][2:4,2:4,:,t0].astype(LD);dS=S-a['salt'][2:4,2:4,:,t0].astype(LD);pe=LD(settings['grav'])*LD(1024)*np.sum((-LD('0.000167')*dT+LD('0.00078')*dS)*h*a['zt'].astype(LD)*area,dtype=LD)
  check(abs(pe-totals['work_J'])<=LD(expected['allocation']['PE_recovery_bound_J']),'independent PE work')
  for name in ('temp','salt'):
   x=a[name][2:4,2:4,:,t0].astype(LD);y=b[name][2:4,2:4,:,t1].astype(LD);weight=area*h;check(abs(np.sum((y-x)*weight,dtype=LD))<=LD('1e-12')*(abs(np.sum(x*weight,dtype=LD))+1),'tracer inventory '+name)
 guard=json.loads(checked(SPEC['parent_guard']).read_text())['resource_budget'];check(guard['seconds']<=primary['budget']['timeout_seconds'] and guard['sampled_peak_process_tree_mib']<=primary['budget']['process_memory_mib'],'original resource guard')
 report.update(status='verified',parent=SPEC['parent'],bank_relative_error=float(np.max(abs(E-new-work-heat))/np.max(abs(E))),root_maximum_residual=float(np.max(abs(factors-phi))),potential_energy_error_J=float(abs(pe-totals['work_J'])),decision='One native unsheared stable linear-EOS coupled-rate primal step passes independent dense tracer, root, bank, energy and inventory reconstruction. V1 tracing failure is preserved. Native JAX derivatives, temporal convergence, global uniqueness and broader physics remain open; no production adoption follows.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;out=ROOT/'native-finite-energy-coupled-primal-saved-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ('status','checks','error')}),flush=True)
