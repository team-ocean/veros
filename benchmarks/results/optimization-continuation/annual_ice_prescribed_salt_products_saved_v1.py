"""Independent saved physics, linear systems and derivative decisions."""
import ast,copy,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'annual-ice-prescribed-salt-products-saved-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-ice-prescribed-salt-products-saved-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble;P=(14,6);result=dict(status='running',checks=0,model_calls=0,AD_calls=0,GPU_calls=0,cases=[],linear_samples=[],derivative_groups=[],Taylor=[],reverse=[])
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):assert ref(i['path'])==i;return Path(i['path'])
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(c,n):result['checks']+=1;assert bool(c),n
def functions(path,names):
 nodes=[copy.deepcopy(n) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];check(len(nodes)==len(names),'independent frozen functions');exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),globals())
def action(v,absolute=False):
 out=np.zeros(shape,dtype=LD)
 for k,(di,dj) in enumerate(operator['offsets']):
  for i in range(shape[0]):
   if 0<=i+di<shape[0]:
    start,stop=max(0,-int(dj)),min(shape[1],shape[1]-int(dj));c=operator['diagonal_'+str(k)][i,start:stop].astype(LD);out[i,start:stop]+=(abs(c) if absolute else c)*v[i+di,start+dj:stop+dj]
 return out
def whiten(v):
 v=np.asarray(v,dtype=LD);out=v.copy()
 for i in range(60):out[i]=(v[i]-np.sum(chol[i,:i]*out[:i],dtype=LD))/chol[i,i]
 return out
def flux(a):
 old=forcing(a);dt=LD(settings['dt_tracer']);stock=np.maximum(a['temp'][...,-1,int(a['tau'])]-LD(-1.8),0)*a['dzt'][-1];heat=np.where(old['raw']<0,-np.minimum(stock,np.maximum(-old['raw']*dt,0))/dt,old['raw']);return heat,old['rawsalt']
try:
 native=json.loads(checked(S['native']).read_text());reference=json.loads(checked(S['reference']).read_text());primary=json.loads(checked(native['specification']).read_text());rspec=json.loads(checked(reference['specification']).read_text());check(native['status']=='measured_forward' and reference['status']=='measured','completed forward product and reference');check(reference['native_calls_completed']==reference['native_calls_requested']==26,'26 ordinary references');settings=native['settings'];checked(primary['policy']);checked(rspec['helper']);check(native['policy']['helper']==reference['policy']['helper']==primary['policy'],'same changed policy')
 guard=json.loads(checked(S['reference_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean reference guard')
 guard=json.loads(checked(S['native_guard']).read_text());check(guard['status']=='resource_stop' and guard['stop_reason']=='timeout','preserved reverse timeout');raw=json.loads(checked(native['raw_attempt']).read_text());check(raw['stage']=='checkpoint-2' and raw['ordinary_steps']==24 and len(raw['responses'])==12 and len(raw['reverse'])==1,'all selected forward subexperiments complete');check(all(native[k]==v for k,v in raw.items() if k not in ('status','stage')),'no selected numerical evidence altered')
 # Verify each installed kernel changes only the three original ice assignments.
 original_path=checked(native['policy']['original_source']);tree=ast.parse(original_path.read_text());original_kernel=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='set_forcing_kernel');i=next(i for i,n in enumerate(original_kernel.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='mask' for t in n.targets));helper=next(n for n in ast.parse(checked(primary['policy']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='surface_flux')
 for parent in (native,reference):
  installed=ast.parse(checked(parent['policy']['source']).read_text());kernel=next(n for n in installed.body if isinstance(n,ast.FunctionDef) and n.name=='set_forcing_kernel');f=next(n for n in installed.body if isinstance(n,ast.FunctionDef) and n.name=='surface_flux');check(ast.dump(f,include_attributes=False)==ast.dump(helper,include_attributes=False),'exact tested source helper');j=next(j for j,n in enumerate(kernel.body) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='surface_flux');check(i==j,'source location');restored=copy.deepcopy(kernel);restored.body[j:j+1]=copy.deepcopy(original_kernel.body[i:i+3]);check(ast.dump(restored,include_attributes=False)==ast.dump(original_kernel,include_attributes=False),'only three ice assignments replaced')
 functions(checked(S['inventory_helper']),{'inventory','projection','norm'});functions(checked(S['forcing_helper']),{'forcing','local_budget'});operator=load(primary['GPU_operator']);shape=operator['boundary_mask'].shape;check(all(np.array_equal(v,load(native['operator'])[n]) for n,v in operator.items()),'exact native operator');chol=load(S['uncertainty'])['cholesky'][:60,:60].astype(LD);check(chol.shape==(60,60) and np.all(np.diag(chol)>0),'original first-window covariance')
 products_native_baseline=load(native['products'])['baseline'];expected=[dict(initial=native['baseline_initial'],parameters=native['baseline_parameters'])]+[dict(initial=c['initial'],parameters=c['parameters']) for c in native['responses']];observations={};native_observations={};kinds={}
 for ci,(case,declared) in enumerate(zip(reference['cases'],expected,strict=True)):
  check(all(case[n]==v for n,v in declared.items()),'native reference inputs');a0=load(case['initial']);a={n:v.astype(LD) if v.dtype.kind=='f' else v for n,v in a0.items()};initial=a;obs=[];nobs=[]
  for horizon,row in enumerate(case['steps'],1):
   b=load(row['endpoint']);check(a.keys()==b.keys() and len(a)==172,'complete172carry')
   for n,v in b.items():
    check(v.shape==a[n].shape and v.dtype==a[n].dtype and np.isfinite(v).all(),'finite preserved carry '+n)
    if v.dtype.kind=='f':check(v.dtype==np.dtype(LD),'extended arithmetic '+n)
    if n.startswith('diagnostic_'):check(np.array_equal(v,a[n]),'disabled diagnostics')
   check(b['time']-a['time']==settings['dt_tracer'] and b['itt']==a['itt']+1,'clock');check((int(b['taum1']),int(b['tau']),int(b['taup1']))==(int(a['tau']),int(a['taup1']),int(a['taum1'])),'rotation');check(int(b['carry_failure_code'])==0 and int(b['carry_failed_iteration'])==-1,'status')
   for n in ('dxt','dyt','dzt','dzw','xt','yt','maskT','maskU','maskV','maskW','area_t','qnet','qnec','sst_clim','sss_clim','research_heat_mean','research_heat_seasonal','research_salt_mean','research_salt_seasonal','research_wind_mean','research_wind_seasonal'):check(np.array_equal(a[n],b[n]),'fixed input '+n)
   heat,salt=flux(a)
   for n,v in (('forc_temp_surface',heat),('forc_salt_surface',salt)):check(np.allclose(b[n],v,rtol=128*np.finfo(LD).eps,atol=1e-30),'independent source '+n)
   stock=np.maximum(a['temp'][...,-1,int(a['tau'])]-LD(-1.8),0);check(np.all(LD(settings['dt_tracer'])*heat/a['dzt'][-1]>=-stock-500*np.finfo(LD).eps*(abs(stock)+1)),'cooling stock bound');budget=inventory(a,b,settings);local=local_budget(a,b,False);o=projection(b,settings);check(np.allclose(o,load(row['observation'])['values'],rtol=1e-12,atol=1e-12),'64 physical observations');gpu=load(case['native_endpoints'][horizon-1]);ng=projection(gpu,settings);check(np.allclose(o,ng,rtol=1e-10,atol=1e-9),'native extended primal');obs.append(o);nobs.append(np.asarray(products_native_baseline[horizon-1] if ci==0 else native['responses'][ci-1]['values'][horizon-1],dtype=LD));counts={}
   for sample in row['selected_linear_samples']:
    s=load(sample['arrays']);kind=sample['kind'];kinds[kind]=kinds.get(kind,0)+1;counts[kind]=counts.get(kind,0)+1;check(all(v.dtype==np.dtype(LD) and np.isfinite(v).all() for v in s.values()),'saved linear precision');x,rhs=s['solution'],s['rhs']
    if kind=='pressure':
     residual=action(x)-rhs;scale=action(abs(x),True)+abs(rhs);check(np.max(abs(residual-s['residual'])/np.maximum(scale,np.finfo(LD).tiny))<=128*np.finfo(LD).eps,'saved pressure residual');check(norm(residual)<=max(LD('1e-8'),100*np.finfo(float).eps*norm(rhs)),'original pressure limit');check(np.array_equal(b['dpsi'][2:-2,2:-2,int(b['tau'])],x[2:-2,2:-2]),'actual pressure output')
    else:
     residual=np.sum(s['matrix']*x[None,:],axis=1,dtype=LD)-rhs;scale=np.sum(abs(s['matrix'])*abs(x)[None,:],axis=1,dtype=LD)+abs(rhs)
    error=np.max(abs(residual)/np.maximum(scale,np.finfo(LD).tiny));check(error<=128*np.finfo(LD).eps,'independent '+kind+' residual');result['linear_samples'].append(dict(kind=kind,error=float(error),arrays=sample['arrays']))
   check(counts==dict(pressure=1,island=1,TDMA=18),'20 samples per step');check(len(row['solver_monitors'])>0,'retained runtime monitors')
   for monitor in row['solver_monitors']:
    if monitor['kind']=='TDMA':check(monitor['minimum_pivot']>0 and monitor['componentwise_backward_error']<=128*np.finfo(LD).eps,'all TDMA runtime bounds')
   result['cases'].append(dict(label=case['label'],horizon=horizon,inventory=budget,local=local,maximum_primal_difference=float(np.max(abs(o-ng)))));a=b
  key='baseline' if ci==0 else (case['control'],case['epsilon'],case['sign']);observations[key]=np.stack(obs);native_observations[key]=np.stack(nobs)
 check(kinds==dict(pressure=26,island=26,TDMA=468),'520 independently reconstructed linear samples');products=load(native['products']);jac=products['jacobian'].astype(LD);check(jac.shape==(2,64,3),'complete derivative shape');base=observations['baseline'];nativebase=products['baseline'].astype(LD);check(np.allclose(nativebase,base,rtol=1e-10,atol=1e-9),'native baseline observations')
 for horizon in range(2):
  for control in range(3):
   target=whiten(jac[horizon,:,control]);remainders=[]
   for epsilon in primary['FD_scales']:
    # The decimal radius is the declared finite-difference coordinate.
    e=LD(str(epsilon));plus=observations[(control,epsilon,1)][horizon];minus=observations[(control,epsilon,-1)][horizon];central=whiten((plus-minus)/(2*e));nativecentral=whiten((native_observations[(control,epsilon,1)][horizon]-native_observations[(control,epsilon,-1)][horizon])/(2*e));rp=whiten(plus-base[horizon])-e*target;rm=whiten(minus-base[horizon])+e*target;remainders.append(float(max(norm(rp[:60]),norm(rm[:60]))))
    for group in range(5):
     sl=slice(group*15,(group+1)*15) if group<4 else slice(60,64);size=norm(target[sl]);error=norm(central[sl]-target[sl]);nativeerror=norm(nativecentral[sl]-target[sl]);limit=LD('1e-8')+LD('.002')*size;result['derivative_groups'].append(dict(horizon=horizon+1,control=primary['control_indices'][control],epsilon=epsilon,group=group,native_norm=float(size),reference_error=float(error),native_FD_error=float(nativeerror),limit=float(limit),passed=bool(error<=limit),native_FD_passed=bool(nativeerror<=limit)))
   r0,r1=remainders;order=None if min(r0,r1)<=1e-10 else float(np.log(r0/r1)/np.log(3));passes=(order is not None and order>=1.7) or max(r0,r1)<=1e-10;result['Taylor'].append(dict(horizon=horizon+1,control=primary['control_indices'][control],remainders=remainders,order=order,passed=passes))
 # Independent transpose of the three scalar controls, including the cyclic halo.
 a=load(native['baseline_initial']);south=np.broadcast_to((a['yt'][None,2:-2]>-65)&(a['yt'][None,2:-2]<-30),a['maskU'][2:-2,2:-2,-1].shape);wind=south*a['maskU'][2:-2,2:-2,-1];wind=wind/max(np.max(wind),1);check(np.array_equal(wind,load(native['wind_pattern'])['values']),'independent wind pattern');direction=np.zeros_like(a['research_wind_mean']);direction[2:-2,2:-2]=.02*wind;direction[-2:]=direction[2:4];direction[:2]=direction[-4:-2];seed=products['seed'].astype(LD)
 baseparams=load(native['baseline_parameters'])
 for c in native['responses']:
  actual=load(c['initial']);params=load(c['parameters']);coordinate=LD(str(c['epsilon']))*c['sign'];expected_wind=a['research_wind_mean']+np.asarray(direction*float(coordinate),dtype=a['research_wind_mean'].dtype) if c['control']==2 else a['research_wind_mean']
  check(np.allclose(actual['research_wind_mean'],expected_wind,rtol=4*np.finfo(float).eps,atol=1e-25),'independent wind control')
  check(actual.keys()==a.keys() and all(np.array_equal(v,a[n]) for n,v in actual.items() if n!='research_wind_mean'),'all other controlled carry fields')
  for pi,name in enumerate(('K_iso_0','kappaH_0')):
   expected_parameter=LD(baseparams[name])*np.exp(coordinate if c['control']==pi else LD(0));check(np.isclose(params[name],expected_parameter,rtol=4*np.finfo(float).eps,atol=0),'independent physical parameter control')
 for row in native['reverse']:
  k=row['steps'];g=load(row['carry_gradient']);p=load(row['parameter_gradient']);check(all(np.isfinite(v).all() for v in list(g.values())+list(p.values())),'finite full reverse fields');independent=np.array([LD(p['K_iso_0'])*LD(settings['K_iso_0']),LD(p['kappaH_0'])*LD(settings['kappaH_0']),np.sum(g['research_wind_mean'].astype(LD)*direction.astype(LD),dtype=LD)]);expected=seed@jac[k-1];check(np.allclose(independent,row['gradient'],rtol=1e-10,atol=1e-10),'independent control transpose');check(np.allclose(independent,expected,rtol=1e-5,atol=1e-9),'JVP VJP transpose');endpoint=load(row['endpoint']);ordinary=load(native['baseline_endpoints'][k-1]);check(endpoint.keys()==ordinary.keys() and len(endpoint)==172 and all(np.array_equal(v,ordinary[n]) for n,v in endpoint.items()),'all172 bitwise checkpoint replay');result['reverse'].append(dict(horizon=k,independent_gradient=independent.astype(float).tolist(),JVP_contraction=expected.astype(float).tolist(),passed=True))
 result.update(status='verified',producer=ref(__file__),specification=ref(SP),native=S['native'],reference=S['reference'],all_derivative_groups_pass=all(r['passed'] for r in result['derivative_groups']),all_native_FD_groups_pass=all(r['native_FD_passed'] for r in result['derivative_groups']),all_Taylor_checks_pass=all(r['passed'] for r in result['Taylor']),checkpoint_reverse_passes=len(result['reverse'])==2,one_step_checkpoint_reverse_passes=len(result['reverse'])>=1,two_step_reverse='Unresolved after native compilation timeout; no failure of the numerical transpose was observed or inferred.',scope='One/two-step research policy only. Independent inventory/source/local thermal/64feature checks and all520 selected linear systems. Unsaved full TDMA systems covered by frozen-source runtime monitors. Firstwindow original covariance, no new noise or criteria. No annual, neutralbranch identity, originalfailed case repair or physicalice/adoption claim.')
except Exception as e:result.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({n:result.get(n) for n in ('status','all_derivative_groups_pass','all_Taylor_checks_pass','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
