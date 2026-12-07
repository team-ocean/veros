"""Saved-input eighty-digit check of the independent funding bracket."""
from pathlib import Path
import ast,copy,hashlib,json,time,traceback
from decimal import Decimal as D,localcontext
import numpy as np
from symmetric_saved_reference_v2 import from_snapshot
from symmetric_finite_background_reference_v2 import background as old_background
from symmetric_finite_background_reference_v3 import background
B=Path(__file__).resolve().parent;SP=B/'independent-background-bracket-precision-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'independent-background-bracket-precision-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',checks=[],cases=[],native_evaluations=0,AD_calls=0,reference_ODE_integrations=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def dec(v):return D.from_float(float(v))
def high_precision(data,s,k):
 h=list(map(dec,data['h']));d=list(map(dec,data['d']));dt=dec(s['dt_mom']);g=dec(s['grav']);nominal=dec(2e-5);bank=list(map(dec,data['bank'][0]));pre={n:list(map(dec,data['pre'][n][0])) for n in ('temp','salt')};coef=list(map(dec,k[0]));forcing={n:dec(data['forcing'][n][0]) for n in pre}
 def strat(t,salt):return [g*(dec(1.67e-4)*(t[i+1]-t[i])-dec(.78e-3)*(salt[i+1]-salt[i]))/d[i] for i in range(3)]
 npre=strat(pre['temp'],pre['salt'])
 def solve(old,coefficient,force):
  matrix=[[D(int(i==j)) for j in range(4)] for i in range(4)]
  for i in range(3):
   c=dt*coefficient[i]/(2*d[i]);matrix[i][i]+=c/h[i];matrix[i][i+1]-=c/h[i];matrix[i+1][i+1]+=c/h[i+1];matrix[i+1][i]-=c/h[i+1]
  rhs=[2*old[i]-sum(matrix[i][j]*old[j] for j in range(4)) for i in range(4)];rhs[-1]+=dt*force/h[-1]
  for i in range(1,4):
   ratio=matrix[i][i-1]/matrix[i-1][i-1];matrix[i][i]-=ratio*matrix[i-1][i];rhs[i]-=ratio*rhs[i-1]
  out=[D(0)]*4;out[-1]=rhs[-1]/matrix[-1][-1]
  for i in range(2,-1,-1):out[i]=(rhs[i]-matrix[i][i+1]*out[i+1])/matrix[i][i]
  return out
 def work(alpha):
  coefficient=[coef[i]+(nominal*alpha if i<3 else D(0)) for i in range(4)];temp=solve(pre['temp'],coefficient,forcing['temp']);offset=pre['salt'][0];salt=[v+offset for v in solve([v-offset for v in pre['salt']],coefficient,forcing['salt'])];n=strat(temp,salt)
  return [dt*nominal*alpha*(npre[i]+n[i])/2 for i in range(3)]
 feasible=lambda alpha:all(v<=bank[i] for i,v in enumerate(work(alpha)))
 if feasible(D(1)):return D(1)
 lo,hi=D(0),D(1)
 for _ in range(256):
  mid=(lo+hi)/2
  if feasible(mid):lo=mid
  else:hi=mid
 return lo
try:
 checked(SPEC['producer'])
 for item in SPEC['sources']:checked(item)
 p=checked(SPEC['cn_helper']);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='cn'];exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 first=load(SPEC['first_native']);matched=load(SPEC['matched']);third=load(matched['baseline_native']);base_settings=third['settings'];first_data=from_snapshot(read(first['initial']),first['settings']);third_data=from_snapshot(read(third['initial']),base_settings);half_settings=dict(base_settings,dt_mom=base_settings['dt_mom']/2,dt_tracer=base_settings['dt_tracer']/2);end_data=from_snapshot(read(third['endpoint']),half_settings);r=(slice(2,-2),slice(2,-2));first_k=read(first['endpoint'])['kappaM'][r].reshape(-1,4);third_k=read(third['endpoint'])['kappaM'][r].reshape(-1,4);scaled=copy.deepcopy(third_data);scaled['bank']=scaled['bank']*1e-15
 regimes=[('saved-ample',first_data,first['settings'],first_k),('saved-active',third_data,base_settings,third_k),('scaled-near-empty',scaled,half_settings,third_k),('saved-near-empty',end_data,half_settings,third_k)];tol=SPEC['criteria']['bank_relative_eps']*np.finfo(float).eps
 with localcontext() as context:
  context.prec=80
  for label,full,s,full_k in regimes:
   for column in SPEC['columns']:
    data={key:({n:v[column:column+1].copy() for n,v in value.items()} if key in ('pre','forcing') else value[column:column+1].copy() if key in ('bank','npre') else value) for key,value in full.items()};k=full_k[column:column+1];extra,new=background(data,s,k,cn);_,old=old_background(data,s,k,cn);target=high_precision(data,s,k);new_error=float(abs(dec(new[0])-target)/max(target,D('1e-300')));old_error=float(abs(dec(old[0])-target)/max(target,D('1e-300')));report['cases'].append(dict(regime=label,column=column,factor=float(new[0]),old_factor=float(old[0]),high_precision_factor=str(target),relative_error=new_error,old_relative_error=old_error,original_relative_tolerance=tol));save();check(new_error<=tol,'original funding precision against eighty-digit independent CN root')
    if label in ('saved-ample','saved-active'):check(abs(new[0]-old[0])<=tol*max(new[0],old[0]),'previous accepted factor unchanged within original bounds')
 check(len(report['cases'])==12,'maximum twelve scalar saved cases');check(any(v['old_relative_error']>tol for v in report['cases'] if 'near-empty' in v['regime']),'old absolute bracket precision failure demonstrated');report.update(status='verified',independent_tight_funding_bracket_verified=True,scope='Twelve scalar saved-input funding roots only, with actual stored banks and explicitly scaled near-empty numerical precision cases. No new ocean interval or ODE/AD call. The independent reference uses a verified infeasible tight bracket and unchanged64bisections/longdouble physical affordability. High-precision CN independently checks fractions at original500epsilonrelative bounds; native strict nonnegative-store criteria unchanged. No derivative, time-accuracy or all-input robustness claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','independent_tight_funding_bracket_verified','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
