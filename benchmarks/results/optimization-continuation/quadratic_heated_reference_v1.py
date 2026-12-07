"""Two missing nonlinear meridional-grid reference roots at frozen useful precision."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
from pathlib import Path
import ast,hashlib,json,time,traceback,sys
import numpy as np
import scipy
from meridional_symmetric_saved_reference_v1 import from_snapshot as general_snapshot
from symmetric_saved_reference_v2 import half
from quadratic_thermodynamics_v1 import from_snapshot as original_snapshot,stratification,mixing_energy,enthalpy,THETA0
from quadratic_finite_background_reference_v1 import conditional
B=Path(__file__).resolve().parent;SP=B/'quadratic-heated-reference-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'quadratic-heated-reference-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],calibration=[],solutions=[],native_evaluations=0,AD_calls=0,local_roots=0,conditional_integrations=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def arrays(label,values):
 p=OUT/(label+'.npz');np.savez_compressed(p,**values);return ref(p)
def equal(a,b):
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 return bool(np.array_equal(a,b))
def from_snapshot(a,s):
 data=general_snapshot(a,s);n=stratification(data['pre']['temp'],data['pre']['salt'],a['dzw'],s);data['npre']=np.concatenate((n,n[:,-1:]),axis=-1);return data
def work(data,k,v):return L(s['rho_0'])*L(s['dt_mom'])*np.sum(k[:,:3].astype(L)*v['nmid'][:,:3].astype(L)*data['volume'][:,:3].astype(L))
def moments(data,k,method):
 report['conditional_integrations']+=1;check(report['conditional_integrations']<=66,'bounded two-root conditional integrations');return conditional(data,s,k,cn,limits,method=method)
def finish(a,data,v):
 mixed={n:a[n][...,int(a['tau'])].copy() for n in ('temp','salt')}
 for n in mixed:mixed[n][2:-2,2:-2]=v[n].reshape(data['shape']);mixed[n][:2]=mixed[n][-4:-2];mixed[n][-2:]=mixed[n][2:4]
 final,_=half(a,s,mixed['temp'],mixed['salt']);r=(slice(2,-2),slice(2,-2));volume=L(data['dx'])*L(data['cross'])*data['h'].astype(L)
 for n in ('temp','salt'):
  initial=np.sum(data[n].astype(L)*volume);pre=np.sum(data['pre'][n].astype(L)*volume);post=np.sum(final[n][r].astype(L)*volume);mix=np.sum(v[n].astype(L)*volume);forcing=L(s['dt_tracer'])*L(data['dx'])*L(data['cross'])*np.sum(data['forcing'][n].astype(L));bound=L(crit['inventory_relative'])*max(1,abs(initial));check(abs(pre-initial)<=bound and abs(post-mix)<=bound and abs(post-initial-forcing)<=bound,'original forced inventory through both transport halves '+n)
 check(np.all(stratification(final['temp'][r],final['salt'][r],a['dzw'],s)>0),'stable actual nonlinear final tracer state');return {n:final[n][r] for n in final}
try:
 checked(SPEC['producer'])
 for item in SPEC['sources']:checked(item)
 for item,names in [(SPEC['construction_helper'],{'finer_snapshot','invariants'}),(SPEC['cn_helper'],{'cn'}),(SPEC['physical_helper'],{'physical'})]:
  path=checked(item);nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),globals())
 report['runtime']=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,affinity=sorted(os.sched_getaffinity(0)));coarse_work=[];fine_work=[]
 for point in SPEC['points']:
  raw=load(point['native']);audit=load(point['audit']);a,b=read(raw['initial']),read(raw['endpoint']);s=raw['settings'];crit=SPEC['physical_criteria'];CONSTANTS=dict(zt=a['zt']);limits=np.array([40.,100.,160.,80.]);check(s['eq_of_state_type']==2 and np.all(a['forc_temp_surface'][2:-2,2:-2]==1e-4) and np.all(a['forc_salt_surface']==0) and audit['complete_native_capped_primal_verified'],'accepted same nonlinear heated coarse point');data2=from_snapshot(a,s);check(equal(data2,original_snapshot(a,s)),'generalized data exactly reproduces nonlinear coarse oracle');width=a['dzw'].astype(L).copy();width[-1]/=2;k2=b['kappaM'][2:-2,2:-2];value=L(s['rho_0'])*L(s['dt_mom'])*np.sum(k2[...,:3].astype(L)*b['research_capped_nmid'][2:-2,2:-2,:3].astype(L)*a['area_t'][2:-2,2:-2,None].astype(L)*width[:3]);check(abs(value-L(audit['mixing_work_J']))<=L('.01'),'accepted coarse work independently calibrated');coarse_work.append(value);report['calibration'].append(dict(control=point['control'],native=point['native'],audit=point['audit'],work_J=float(value)))
  a4=finer_snapshot(a,4);data=from_snapshot(a4,dict(s,ny=4));c2,c4=invariants(a,data2),invariants(a4,data);eps=L(np.finfo(float).eps);check(all(abs(L(c2[n])-L(c4[n]))<=500*eps*max(1,abs(L(c2[n]))) for n in c2),'original domain,mode energy and inventories preserved');t=int(a['tau']);check(np.array_equal(a['v'][2:-2,2,:,t],a4['v'][2:-2,3,:,t]),'shared meridional face preserved');averaged=a4['w'][2:-2,2:-2].reshape(64,2,2,4,3).mean(axis=2);check(np.max(abs(averaged-a['w'][2:-2,2:-2]))<=500*eps*np.max(abs(a['w'][2:-2,2:-2])),'nested physical continuity preserved');q=data['up'].astype(L);volume=data['volume'].astype(L).ravel();check(np.all(q-np.diag(np.diag(q))>=0) and np.max(abs(volume@q))<=500*eps*np.max(volume@abs(q)),'positive conservative finer nonlinear energy transport');input_ref=arrays('input-'+str(point['control']),a4);y2=(np.arange(2)+.5)*1e5;y4=(np.arange(4)+.5)*5e4;k=np.empty((64,4,4))
  for i in range(64):
   for z in range(4):k[i,:,z]=np.interp(y4,y2,k2[i,:,z])
  k=k.reshape(-1,4);iterations=[];report['local_roots']+=1;check(report['local_roots']<=2,'only two missing nonlinear finer roots');report.update(stage='fine-nonlinear-root-'+str(point['control']));save()
  for iteration in range(32):
   v=moments(data,k,'DOP853');error=float(np.max(abs(k-v['target'])/np.maximum(k,v['target'])));work_error=float(abs(work(data,k,v)-work(data,v['target'],v)));iterations.append(dict(iteration=iteration+1,root_relative=error,moment_work_J=work_error));report['active_iterations']=iterations;save()
   if error<=1e-13 and work_error<=.01:break
   k=v['target']
  check(error<=1e-13 and work_error<=.01,'original finer nonlinear root and scalar-work convergence');physical_summary=physical(data,s,k,v,crit,limits);other=moments(data,k,'RK45');independent_summary=physical(data,s,k,other,crit,limits);check(all(np.allclose(v[n],other[n],rtol=1e-11,atol=1e-16) for n in ('end','mean','target','heat')),'original independent nonlinear moment criteria');fine=work(data,k,other);check(abs(fine-work(data,k,v))<=L('.01') and abs(fine-work(data,other['target'],other))<=L('.01'),'original independent finer point-work precision');final=finish(a4,data,other);fields=dict(k=k,**{n:other[n] for n in ('temp','salt','nmid','u','v','production','end','mean','target','heat','transport','background','background_factor','stress')});fields.update(final_temp=final['temp'],final_salt=final['salt'],nonlinear_conversion=mixing_energy(data,s,k,other,a['zt'])['conversion_rate']);solution_ref=arrays('solution-'+str(point['control']),fields);fine_work.append(fine);report['solutions'].append(dict(control=point['control'],input=input_ref,fields=solution_ref,work_J=float(fine),iterations=iterations,physical=physical_summary,independent_physical=independent_summary,coarse_invariants=c2,fine_invariants=c4));save()
 coarse=coarse_work[1]-coarse_work[0];fine=fine_work[1]-fine_work[0];shift=fine-coarse;budget=L(SPEC['effect_budget_J']);uncertainty=L('.04');passed=abs(shift)+uncertainty<=budget;failed=abs(shift)-uncertainty>budget;check(passed or failed,'nonlinear meridional spatial decision separated from point uncertainty');report.pop('active_iterations',None);report.update(status='verified',stage='complete',quadratic_heated_reference_screen_passed=bool(passed),coarse_effect_J=float(coarse),fine_effect_J=float(fine),effect_shift_J=float(shift),frozen_effect_budget_J=float(budget),point_allowance_J=float(uncertainty),scope='Two missing fixed-positive-heatedquadraticEOS2reference roots under the prescribed sine meridional continuation,Ny2to4atfixedNx64/domain/initialmodeenergy/inventories,oneH. Original nonlinear signed-boundary physical/moment/pointwork checks pass. No finer native or derivative transfer,continuum bound,time convergence,longer-horizon,inference or adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','local_roots','conditional_integrations','coarse_effect_J','fine_effect_J','effect_shift_J','quadratic_heated_reference_screen_passed','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
