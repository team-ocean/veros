"""Independent two-state coupled sensible-heat-cap pilot reconstruction."""
import ast,copy,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'annual-ice-heat-cap-coupled-saved-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-ice-heat-cap-coupled-saved-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble;P=(14,6);result=dict(status='running',checks=0,cases=[],linear_samples=[],native_calls=0,AD_calls=0,GPU_calls=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item;return Path(item['path'])
def load(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(c,n):result['checks']+=1;assert bool(c),n

def functions(path,names):
 nodes=[copy.deepcopy(n) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];check(len(nodes)==len(names),'frozen independent functions');exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),globals())
def action(value,absolute=False):
 output=np.zeros(shape,dtype=LD)
 for k,(di,dj) in enumerate(operator['offsets']):
  for i in range(shape[0]):
   if 0<=i+di<shape[0]:
    start,stop=max(0,-int(dj)),min(shape[1],shape[1]-int(dj));coefficient=operator['diagonal_'+str(k)][i,start:stop].astype(LD);output[i,start:stop]+=(abs(coefficient) if absolute else coefficient)*value[i+di,start+dj:stop+dj]
 return output

def source_oracle(a):
 old=forcing(a);temp=a['temp'][...,-1,int(a['tau'])];dt=LD(settings['dt_tracer']);h=a['dzt'][-1];cooling=old['raw']<0;stock=np.maximum(temp-LD(-1.8),0)*h;request=np.where(cooling,-old['raw']*dt,1);loss=np.minimum(stock,request);fraction=np.where(cooling,loss/request,1);heat=np.where(cooling,-loss/dt,old['raw']);salt=fraction*old['rawsalt']
 return heat,salt,fraction,old

try:
 parent=json.loads(checked(S['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text());checked(primary['producer']);checked(primary['helper']);check(parent['status']=='measured' and parent['native_calls_requested']==parent['native_calls_completed']==2 and parent['AD_calls']==0,'two measured changedpolicy calls');guard=json.loads(checked(S['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean resourceguard')
 crossing=json.loads(checked(primary['crossing_verification']).read_text());candidate=json.loads(checked(primary['candidate_verification']).read_text());check(crossing['status']=='verified' and candidate['status']=='verified_frozen_source','independent incomingstates and source checks')
 original=json.loads(checked(primary['annual_parent']).read_text());settings=original['settings'];preflight=json.loads(checked(primary['preflight_verification']).read_text());functions(checked(preflight['producer']),{'inventory','projection','norm'});functions(checked(crossing['producer']),{'forcing','local_budget'})
 variant=ast.parse(checked(parent['source_variant']).read_text());new=next(n for n in variant.body if isinstance(n,ast.FunctionDef) and n.name=='set_forcing_kernel');old=next(n for n in ast.parse(checked(primary['forcing_source']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='set_forcing_kernel');oldindex=next(i for i,n in enumerate(old.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='mask' for t in n.targets));newindex=next(i for i,n in enumerate(new.body) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='capped_flux');check(oldindex==newindex,'only ice source location replaced');restored=copy.deepcopy(new);restored.body[newindex:newindex+1]=copy.deepcopy(old.body[oldindex:oldindex+3]);check(ast.dump(restored,include_attributes=False)==ast.dump(old,include_attributes=False),'all other forcing code identical')
 frozen=next(n for n in ast.parse(checked(primary['source_candidate']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='capped_flux');actual=next(n for n in variant.body if isinstance(n,ast.FunctionDef) and n.name=='capped_flux');check(ast.dump(frozen,include_attributes=False)==ast.dump(actual,include_attributes=False),'exact testedcap implementation')
 operator=load(primary['GPU_operator']);shape=operator['boundary_mask'].shape;states={};kinds={}
 for declared,case in zip(primary['cases'],parent['cases'],strict=True):
  check(all(case[k]==v for k,v in declared.items()),'declared input identity');a,b=load(case['initial']),load(case['endpoint']);initial=a;origin=json.loads(checked(case['source_report']).read_text());check(case['numerical_runtime']==origin['source_runtime'],'unchanged numerical runtime');check(a.keys()==b.keys() and len(a)==172,'complete172field carry');check(all(a[n].dtype==b[n].dtype and a[n].shape==b[n].shape and np.isfinite(b[n]).all() for n in a),'finite same-shaped typed carry')
  for n in a:
   if a[n].dtype.kind=='f':check(a[n].dtype==np.dtype(LD),'extended floating carry')
   if n.startswith('diagnostic_'):check(np.array_equal(a[n],b[n]),'disabled diagnostic replay')
  check(b['time']-a['time']==settings['dt_tracer'] and int(b['itt'])==int(a['itt'])+1,'one-day clock');check((int(b['taum1']),int(b['tau']),int(b['taup1']))==(int(a['tau']),int(a['taup1']),int(a['taum1'])),'history rotation');check(int(b['carry_failure_code'])==0 and int(b['carry_failed_iteration'])==-1,'native status')
  for n in ('dxt','dyt','dzt','dzw','xt','yt','maskT','maskU','maskV','maskW','area_t','qnet','qnec','sst_clim','sss_clim','research_heat_mean','research_heat_seasonal','research_salt_mean','research_salt_seasonal','research_wind_mean','research_wind_seasonal'):check(np.array_equal(a[n],b[n]),'unchanged input geometry/forcing '+n)
  for n in ('research_heat_mean','research_heat_seasonal','research_salt_mean','research_salt_seasonal'):check(np.all(a[n]==0),'zero researchheat/salt scope')
  heat,salt,fraction,oldflux=source_oracle(a)
  for n,value in [('forc_temp_surface',heat),('forc_salt_surface',salt)]:check(np.allclose(b[n],value,rtol=128*np.finfo(LD).eps,atol=1e-30),'independent source withdrawal '+n)
  stock=np.maximum(a['temp'][...,-1,int(a['tau'])]-LD(-1.8),0);increment=LD(settings['dt_tracer'])*heat/a['dzt'][-1];check(np.all(increment>=-stock-500*np.finfo(LD).eps*(abs(stock)+1)),'isolated sensibleheat bound');check(np.all((fraction>=0)&(fraction<=1)),'sourcefraction bound')
  budget=inventory(a,b,settings)
  for name in budget:
   for key,value in budget[name].items():check(np.isclose(value,case['physical_inventory'][name][key],rtol=1e-12,atol=1e-8),'independent inventory monitor')
  local=local_budget(a,b,False);observation=load(case['observation'])['values'];independent=projection(b,settings);check(np.allclose(observation,independent,rtol=1e-12,atol=1e-12),'independent full observation projection')
  case_kinds={}
  for sample in case['selected_linear_samples']:
   saved=load(sample['arrays']);kind=sample['kind'];kinds[kind]=kinds.get(kind,0)+1;case_kinds[kind]=case_kinds.get(kind,0)+1;x,rhs=saved['solution'].astype(LD),saved['rhs'].astype(LD);check(all(v.dtype==np.dtype(LD) and np.isfinite(v).all() for v in saved.values()),'extended saved linear system')
   if kind=='pressure':
    residual=action(x)-rhs;scale=action(abs(x),True)+abs(rhs);check(np.max(abs(residual-saved['residual'])/np.maximum(scale,np.finfo(LD).tiny))<=128*np.finfo(LD).eps,'independent pressure residual archive');check(norm(residual)<=max(LD('1e-8'),100*np.finfo(float).eps*norm(rhs)),'original physical pressure residual');check(np.array_equal(b['dpsi'][2:-2,2:-2,int(b['tau'])],x[2:-2,2:-2]),'actual native pressure output')
   else:
    matrix=saved['matrix'].astype(LD);residual=np.sum(matrix*x[None,:],axis=1,dtype=LD)-rhs;scale=np.sum(abs(matrix)*abs(x)[None,:],axis=1,dtype=LD)+abs(rhs)
   backward=np.max(abs(residual)/np.maximum(scale,np.finfo(LD).tiny));check(backward<=128*np.finfo(LD).eps,'independent '+kind+' backward error');result['linear_samples'].append(dict(kind=kind,error=float(backward),arrays=sample['arrays']))
  check(case_kinds==dict(pressure=1,island=1,TDMA=18),'all selected coupled linear systems')
  for monitor in case['solver_monitors']:
   if monitor['kind']=='TDMA':check(monitor['minimum_pivot']>0 and monitor['componentwise_backward_error']<=128*np.finfo(LD).eps,'retained full TDMA runtime monitors')
  t0,t1=int(a['tau']),int(b['tau']);states[case['label']]=(a,b);result['cases'].append(dict(label=case['label'],initial=case['initial'],endpoint=case['endpoint'],inventory=budget,local_budget=local,temperature_before=str(a['temp'][P+(-1,t0)]),temperature_after=str(b['temp'][P+(-1,t1)]),source_heat=str(heat[P]),source_salt=str(salt[P]),source_fraction=str(fraction[P])))
 a0,b0=states['baseline'];a1,b1=states['negative'];check(a0['time']==a1['time'] and b0['time']==b1['time'],'matched pairclock');incoming=a1['temp'][P+(-1,int(a1['tau']))]-a0['temp'][P+(-1,int(a0['tau']))];outgoing=b1['temp'][P+(-1,int(b1['tau']))]-b0['temp'][P+(-1,int(b0['tau']))];ratio=abs(outgoing/incoming);passes=bool(ratio<=primary['coupled_response_criterion']['maximum_local_separation_amplification']);check(kinds==dict(pressure=2,island=2,TDMA=36),'all40selected linear systems')
 result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=S['parent'],coupled_pilot_passes=passes,incoming_temperature_separation=str(incoming),outgoing_temperature_separation=str(outgoing),local_response_amplification=float(ratio),maximum_local_response_amplification=primary['coupled_response_criterion']['maximum_local_separation_amplification'],runtime_monitor_limit='Producer asserts full TDMA residual/pivot limits before reporting, but clears the shared monitor lists afterward; numerical per-system monitor values are not retained. All40selected linear samples remain and are independently reconstructed. No rerun was performed to add this observer.',scope='Changedpolicy two-state one-day pilot only, exact172carry. Independent surfacewithdrawal, isolatedstock bound, globalheat/salt inventories, fullobservations, localstagedT and40selected pressure/island/TDMA systems. Fullunsaved TDMA systems remain frozen-source runtime monitors. No fullannual response, originalbranch/Taylor clearance, source-smoothness or physicalseaice/adoption claim.')
except Exception as e:result.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result.get(k) for k in ('status','coupled_pilot_passes','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
