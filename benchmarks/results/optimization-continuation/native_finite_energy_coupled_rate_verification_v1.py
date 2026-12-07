"""Independently reconstruct the saved coupled-rate candidate and budgets."""
import ast,copy,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;SPEC=json.loads((ROOT/'native-finite-energy-coupled-rate-verification-v1-specification.json').read_text());LD=np.longdouble;START=time.perf_counter();report=dict(status='running',checks=0,model_calls=0,AD_calls=0,GPU_calls=0)
def checked(item):
 p=Path(item['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p);return p
def check(value,name):
 report['checks']+=1;assert bool(value),name
try:
 measured=json.loads(checked(SPEC['parent']).read_text());check(measured['status']=='measured','measured saved feasibility')
 primal_ver=json.loads(checked(SPEC['primal_verification']).read_text());primal=json.loads(checked(primal_ver['parent']).read_text());run=next(x for x in primal['runs'] if x['label']=='limited-1');settings=run['settings']
 prior=json.loads(checked(SPEC['independent_solver_verification']).read_text());check(prior['status']=='verified_completed_slice','independent native solver prerequisite')
 source=checked(prior['producer']);names={'matrix','solve'};nodes=[copy.deepcopy(n) for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];check(len(nodes)==2,'independent matrix and pivoted solve source')
 scope=dict(np=np,LD=LD);exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(source),'exec'),scope)
 fine=json.loads(checked(SPEC['temporal_recovery']).read_text())['levels'][-1]['allocation']
 with np.load(checked(run['initial']),allow_pickle=False) as a,np.load(checked(run['endpoint']),allow_pickle=False) as b:
  tau=int(a['tau']);T0=a['temp'][2,2,:,tau].astype(LD);S0=a['salt'][2,2,:,tau].astype(LD);E=a['tke'][2,2,:,tau].astype(LD);h=a['dzt'].astype(LD);distance=a['dzw'].astype(LD);dt=LD(settings['dt_tracer']);rho=LD(settings['rho_0']);grav=LD(settings['grav']);
  nominal=(b['kappaM']/b['Prandtlnumber'])[2,2].astype(LD);gamma=(settings['c_eps']*b['sqrttke']/b['mxl'])[2,2].astype(LD);f=np.asarray(measured['starts'][0]['root'],dtype=LD);k=nominal.copy();k[:-1]*=f
  mat=scope['matrix'](k,h,distance,dt);T=scope['solve'](mat,T0);S=scope['solve'](mat,S0)
  N=grav*LD(1024)/rho*(LD('0.000167')*np.diff(T)-LD('0.00078')*np.diff(S))/distance[:-1]
  q=dt*(gamma[:-1]+nominal[:-1]*N/E[:-1]);phi=-np.expm1(-q)/q
  check(np.all(N>=0) and np.all(q>0) and np.max(abs(f-phi))<=LD('1e-10'),'coupled root and stable state')
  bank=E.copy();bank[:-1]*=np.exp(-q);bank[-1]*=np.exp(-dt*gamma[-1]);work=np.zeros_like(E);work[:-1]=dt*nominal[:-1]*f*N;heat=E-bank-work
  check(np.all(bank>=0) and np.all(work>=0) and np.all(heat>=0),'positive bank/work/heat')
  width=distance.copy();width[-1]/=2;weights=rho*np.sum(a['area_t'][2:4,2:4].astype(LD))*width
  totals=dict(initial_bank_J=np.sum(E*weights,dtype=LD),work_J=np.sum(work*weights,dtype=LD),heat_J=np.sum(heat*weights,dtype=LD),remaining_bank_J=np.sum(bank*weights,dtype=LD))
  for key,value in totals.items():check(abs(value-LD(measured['allocation'][key]))<=LD(1),'independent '+key)
  pe=grav*LD(1024)*np.sum((-LD('0.000167')*(T-T0)+LD('0.00078')*(S-S0))*h*a['zt'].astype(LD),dtype=LD)*np.sum(a['area_t'][2:4,2:4].astype(LD))
  check(abs(pe-totals['work_J'])<=LD(measured['allocation']['PE_recovery_bound_J']),'independent potential energy work')
  work_fraction=abs(totals['work_J']-LD(fine['actual_mixing_work_J']))/totals['initial_bank_J'];heat_fraction=abs(totals['heat_J']-LD(fine['TKE_heat_J']))/totals['initial_bank_J']
  check(abs(work_fraction-LD(measured['work_difference_fraction_of_initial_bank']))<LD('1e-9'),'work screen');check(abs(heat_fraction-LD(measured['heat_difference_fraction_of_initial_bank']))<LD('1e-9'),'heat screen')
  check((work_fraction<=LD('.01'))==measured['one_percent_work_screen'] and (heat_fraction<=LD('.01'))==measured['one_percent_heat_screen'],'original screen decisions')
 report.update(status='verified',parent=SPEC['parent'],work_difference_fraction=float(work_fraction),heat_difference_fraction=float(heat_fraction),root_maximum_residual=float(np.max(abs(f-phi))),
  decision='Independent longdouble dense solve confirms this saved, unsheared linear-EOS frozen-rate root and energy screen. Four reported starting points are not a proof of global uniqueness. Finest saved trajectory is not an exact reference; no native/derivative/global adoption follows.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;out=ROOT/'native-finite-energy-coupled-rate-verification-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ('status','checks','error')}),flush=True)
