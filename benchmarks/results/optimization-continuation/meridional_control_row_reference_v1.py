"""Independent fixed-domain meridional continuation of the accepted source map."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
from pathlib import Path
import ast,hashlib,json,time,traceback,sys
import numpy as np
import scipy
from symmetric_saved_reference_v2 import from_snapshot as original_data,half
from meridional_symmetric_saved_reference_v1 import from_snapshot
from symmetric_finite_background_reference_v4 import conditional
B=Path(__file__).resolve().parent;SP=B/'meridional-control-row-reference-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'meridional-control-row-reference-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],calibration=[],solutions=[],native_evaluations=0,AD_calls=0,local_roots=0,conditional_integrations=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def equal(a,b):
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[n],b[n]) for n in a)
 return bool(np.array_equal(a,b))
def arrays(label,values):
 p=OUT/(label+'.npz');assert not p.exists();np.savez_compressed(p,**values);return ref(p)
def finer_snapshot(a,ny):
 nx,nz=64,4;shape=(nx+4,ny+4,nz);dy=SPEC['meridional_domain_m']/ny;b={n:a[n].copy() for n in ('tau','taum1','taup1','dzt','dzw','zt','dxt')};b.update(dyt=np.full(ny+4,dy),cost=np.ones(ny+4),cosu=np.ones(ny+4))
 def periodic(v):v[:2]=v[-4:-2];v[-2:]=v[2:4];return v
 mask=np.zeros(shape);mask[2:-2,2:-2]=1;b['maskT']=periodic(mask);b['maskW']=b['maskT'].copy();b['maskU']=b['maskT'].copy();b['maskV']=np.zeros(shape);b['maskV'][:,:-1]=np.minimum(b['maskT'][:,:-1],b['maskT'][:,1:])
 for n in ('u','temp','salt','tke'):
  v=np.zeros(shape+(3,));v[2:-2,2:-2]=a[n][2:-2,2:3];b[n]=periodic(v)
 b['v']=np.zeros(shape+(3,))
 for j in range(ny-1):b['v'][2:-2,j+2]=a['v'][2:-2,2]*np.sin(np.pi*(j+1)/ny)
 b['v']=periodic(b['v']);b['w']=np.zeros(shape+(3,))
 for slot in range(3):
  up=np.cumsum(b['u'][...,slot].astype(L)*b['dzt'].astype(L),axis=-1);vp=np.cumsum(b['v'][...,slot].astype(L)*b['dzt'].astype(L),axis=-1);div=(up[1:,1:]-up[:-1,1:])/b['dxt'][1:,None,None].astype(L)+(vp[1:,1:]-vp[1:,:-1])/L(dy);b['w'][1:,1:,:,slot]=(-div*b['maskW'][1:,1:]).astype(float)
 for n in ('dtemp','dsalt'):b[n]=np.zeros(shape+(3,))
 b['research_background_energy']=np.zeros(shape);b['research_background_energy'][2:-2,2:-2]=a['research_background_energy'][2:-2,2:3];b['research_background_energy']=periodic(b['research_background_energy'])
 for n in ('forc_temp_surface','forc_salt_surface'):
  v=np.zeros(shape[:2]);v[2:-2,2:-2]=a[n][2:-2,2:3];b[n]=periodic(v)
 return b
def invariants(a,data):
 r=(slice(2,-2),slice(2,-2));t=int(a['tau']);area=L(data['dx'])*L(data['cross']);h=data['h'].astype(L);wv=data['volume'].astype(L);volume=area*h;return dict(area=float(area*np.prod(data['shape'][:2])),TKE=float(np.sum(data['energy'].astype(L)*wv)),bank=float(np.sum(data['bank'].astype(L)*wv)),temp=float(np.sum(data['temp'].astype(L)*volume)),salt=float(np.sum(data['salt'].astype(L)*volume)),U_KE=float(np.sum(a['u'][r][...,t].astype(L)**2*volume)),V_KE=float(np.sum(a['v'][r][...,t].astype(L)**2*volume*a['maskV'][r])))
def moments(data,k,method):
 report['conditional_integrations']+=1;check(report['conditional_integrations']<=SPEC['budget']['conditional_integrations'],'bounded new reference integrations');return conditional(data,s,k,cn,limits,method=method)
def work(data,k,v):return L(s['rho_0'])*L(s['dt_mom'])*np.sum(k[:,:3].astype(L)*v['nmid'][:,:3].astype(L)*data['volume'][:,:3].astype(L))
def finish(a,data,v):
 mixed={n:a[n][...,int(a['tau'])].copy() for n in ('temp','salt')}
 for n in mixed:mixed[n][2:-2,2:-2]=v[n].reshape(data['shape']);mixed[n][:2]=mixed[n][-4:-2];mixed[n][-2:]=mixed[n][2:4]
 final,_=half(a,s,mixed['temp'],mixed['salt']);r=(slice(2,-2),slice(2,-2));area=L(data['dx'])*L(data['cross']);vol=area*data['h'].astype(L)
 for n in ('temp','salt'):
  initial=np.sum(data[n].astype(L)*vol);pre=np.sum(data['pre'][n].astype(L)*vol);post=np.sum(final[n][r].astype(L)*vol);mix=np.sum(v[n].astype(L)*vol);forcing=L(s['dt_tracer'])*area*np.sum(data['forcing'][n].astype(L));bound=L(crit['inventory_relative'])*max(1,abs(initial));check(abs(pre-initial)<=bound and abs(post-mix)<=bound and abs(post-initial-forcing)<=bound,'original global inventory through both transport halves '+n)
 n=s['grav']*(1.67e-4*np.diff(final['temp'][r],axis=-1)-.78e-3*np.diff(final['salt'][r],axis=-1))/a['dzw'][:-1];check(np.all(n>0),'stable actual final tracer state');return {n:final[n][r] for n in ('temp','salt')}
try:
 checked(SPEC['producer'])
 for item in SPEC['sources']:checked(item)
 for item,names in [(SPEC['cn_helper'],{'cn'}),(SPEC['physical_helper'],{'physical'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 report['runtime']=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,longdouble_mantissa_bits=np.finfo(L).nmant+1,affinity=sorted(os.sched_getaffinity(0)))
 accepted=load(SPEC['accepted_control']);coarse=load(SPEC['coarse_batch']);previous=load(SPEC['finer_reference']);check(accepted['status']=='verified' and accepted['meridional_amplitude_finite_prediction_verified'] and previous['paired_meridional_reference_screen_passed'],'accepted coarse meridional response and finer baseline')
 baseline=previous['solutions'][0];check(baseline['control']==1.,'reuse exact finer baseline');basefields=read(baseline['fields']);baseinput=read(baseline['input']);base_native=load(coarse['baseline_native']);s=base_native['settings'];crit=SPEC['physical_criteria'];limits=np.array([40.,100.,160.,80.]);r=(slice(2,-2),slice(2,-2));CONSTANTS=dict(zt=baseinput['zt'])
 def coarse_work(item):
  raw=load(item['native']);audit=load(item['audit']);a,b=read(raw['initial']),read(raw['endpoint']);check(audit['complete_native_capped_primal_verified'],'reused independently verified coarse point');width=a['dzw'].astype(L).copy();width[-1]/=2;value=L(s['rho_0'])*L(s['dt_mom'])*np.sum(b['kappaM'][r][...,:3].astype(L)*b['research_capped_nmid'][r][...,:3].astype(L)*a['area_t'][r][...,None].astype(L)*width[:3]);check(abs(value-L(audit['mixing_work_J']))<=L('.01'),'reconstructed coarse physical work');return value,a,raw
 basework,coarseinput,_=coarse_work(dict(native=coarse['baseline_native'],audit=coarse['baseline_audit']));point=next(c for c in coarse['cases'] if c['control']==1.001);positive,a,raw=coarse_work(point);check(all(np.array_equal(a[n],coarseinput[n]) for n in a if n not in ('v','w')) and np.array_equal(a['v'],coarseinput['v']*1.001),'only accepted meridional amplitude and actual continuity differ')
 a4=finer_snapshot(a,4);data=from_snapshot(a4,dict(s,ny=4));data2=from_snapshot(a,s);c2,c4=invariants(a,data2),invariants(a4,data);eps=L(np.finfo(float).eps);check(all(abs(L(c2[n])-L(c4[n]))<=500*eps*max(1,abs(L(c2[n]))) for n in c2),'original mode-energy and inventory invariants preserved at new control');t=int(a['tau']);check(np.array_equal(a['v'][2:-2,2,:,t],a4['v'][2:-2,3,:,t]),'same original shared Vface');averaged=a4['w'][r].reshape(64,2,2,4,3).mean(axis=2);check(np.max(abs(averaged-a['w'][r]))<=500*eps*np.max(abs(a['w'][r])),'nested actual continuity at new control');check(all(np.array_equal(a4[n],baseinput[n]) for n in a4 if n not in ('v','w')),'same finer baseline thermodynamic and geometry inputs')
 q=data['up'].astype(L);volume=data['volume'].astype(L).ravel();check(np.all(q-np.diag(np.diag(q))>=0) and np.max(abs(volume@q))<=500*eps*np.max(volume@abs(q)),'positive conservative finer transport');input_ref=arrays('input-1.001',a4);k=basefields['k'].copy();report.update(stage='fine-positive-root',local_roots=1);iterations=[];save()
 for iteration in range(SPEC['budget']['maximum_fixed_point_iterations']):
  v=moments(data,k,'DOP853');error=float(np.max(abs(k-v['target'])/np.maximum(k,v['target'])));moment_work=float(abs(work(data,k,v)-work(data,v['target'],v)));iterations.append(dict(iteration=iteration+1,root_relative=error,moment_work_J=moment_work));report['active_iterations']=iterations;save()
  if error<=SPEC['iteration_relative_tolerance'] and moment_work<=SPEC['point_work_J']:break
  k=v['target']
 check(error<=SPEC['iteration_relative_tolerance'] and moment_work<=SPEC['point_work_J'],'original fine constitutive root and point-work convergence');summary=physical(data,s,k,v,crit,limits);independent=moments(data,k,'RK45');independent_summary=physical(data,s,k,independent,crit,limits);check(all(np.allclose(v[n],independent[n],rtol=1e-11,atol=1e-16) for n in ('end','mean','target','heat')),'original independent moment criteria');fine=work(data,k,independent);check(abs(fine-work(data,independent['target'],independent))<=L('.01') and abs(fine-work(data,k,v))<=L('.01'),'original independent point-work precision');final=finish(a4,data,independent)
 fields=arrays('solution-1.001',dict(k=k,**{n:independent[n] for n in ('temp','salt','nmid','u','v','production','end','mean','target','heat','transport','background','background_factor','stress')},final_temp=final['temp'],final_salt=final['salt']));report['solutions']=[dict(control=1.001,nx=64,ny=4,input=input_ref,fields=fields,iterations=iterations,work_J=float(fine),coarse_invariants=c2,fine_invariants=c4,physical=summary,independent_physical=independent_summary)]
 basedata=from_snapshot(baseinput,dict(s,ny=4));finebase=work(basedata,basefields['k'],basefields);check(abs(finebase-L(baseline['work_J']))<=L('.01'),'reused finer reference baseline work');coarse_effect=positive-basework;fine_effect=fine-finebase;shift=fine_effect-coarse_effect;budget=L(SPEC['effect_budget_J']);uncertainty=L('.04');passed=abs(shift)+uncertainty<=budget;failed=abs(shift)-uncertainty>budget;check(passed or failed,'meridional-control decision separated from point-work uncertainty');report.pop('active_iterations',None);report.update(status='verified',stage='complete',meridional_control_reference_screen_passed=bool(passed),coarse_effect_J=float(coarse_effect),fine_effect_J=float(fine_effect),effect_shift_J=float(shift),effect_budget_J=float(budget),point_precision_allowance_J=float(uncertainty),finer_baseline=baseline,coarse_positive=point,coarse_baseline=dict(native=coarse['baseline_native'],audit=coarse['baseline_audit']),scope='One prescribed sine meridional continuation for the new meridional-amplitude control through oneH. Both baselines and coarse positive point reused; one finer reference root only. No finer native point,derivative transfer,continuum bound,longer-time,inference or physical-adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','local_roots','conditional_integrations','coarse_effect_J','fine_effect_J','effect_shift_J','meridional_control_reference_screen_passed','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
