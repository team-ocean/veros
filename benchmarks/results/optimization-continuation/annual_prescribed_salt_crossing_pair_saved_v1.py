"""Independent actual crossing-pair source, budgets and response reconstruction."""
import ast,copy,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'annual-prescribed-salt-crossing-pair-saved-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-prescribed-salt-crossing-pair-saved-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble;P=(14,6);result=dict(status='running',checks=0,model_calls=0,AD_calls=0,GPU_calls=0,cases=[],linear_samples=[],pair_response=[])
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):assert ref(i['path'])==i;return Path(i['path'])
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(c,n):result['checks']+=1;assert bool(c),n
def functions(path,names):
 nodes=[copy.deepcopy(n) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];check(len(nodes)==len(names),'frozen independent functions');exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),globals())
def action(v,absolute=False):
 out=np.zeros(shape,dtype=LD)
 for k,(di,dj) in enumerate(operator['offsets']):
  for i in range(shape[0]):
   if 0<=i+di<shape[0]:
    start,stop=max(0,-int(dj)),min(shape[1],shape[1]-int(dj));c=operator['diagonal_'+str(k)][i,start:stop].astype(LD);out[i,start:stop]+=(abs(c) if absolute else c)*v[i+di,start+dj:stop+dj]
 return out
def source(a):
 old=forcing(a);dt=LD(settings['dt_tracer']);stock=np.maximum(a['temp'][...,-1,int(a['tau'])]-LD(-1.8),0)*a['dzt'][-1];heat=np.where(old['raw']<0,-np.minimum(stock,np.maximum(-old['raw']*dt,0))/dt,old['raw']);return heat,old['rawsalt']
try:
 parent=json.loads(checked(S['parent']).read_text());spec=json.loads(checked(parent['specification']).read_text());checked(spec['producer']);checked(spec['helper']);guard=json.loads(checked(S['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean resource guard');check(parent['status']=='measured' and parent['native_calls_completed']==parent['native_calls_requested']==4 and parent['AD_calls']==parent['GPU_calls']==0,'exact four newsource calls');admission=json.loads(checked(spec['reverse_decision']).read_text());check(admission['status']=='verified' and admission['scientific_gates']['local_gate_passes'],'admitted local product gate');crossing=json.loads(checked(spec['crossing_verification']).read_text());check(crossing['status']=='verified','verified actual incoming pair');check([c['initial'] for c in spec['cases']]==[crossing['baseline_complete'],crossing['negative_complete']],'exact actual saved pair')
 native=json.loads(checked(spec['native']).read_text());settings=native['settings'];functions(checked(spec['inventory_helper']),{'inventory','projection','norm'});functions(checked(S['forcing_helper']),{'forcing','local_budget'});operator=load(spec['GPU_operator']);shape=operator['boundary_mask'].shape
 installed=ast.parse(checked(parent['policy']['source']).read_text());kernel=next(n for n in installed.body if isinstance(n,ast.FunctionDef) and n.name=='set_forcing_kernel');helper=next(n for n in installed.body if isinstance(n,ast.FunctionDef) and n.name=='surface_flux');original=next(n for n in ast.parse(checked(parent['policy']['original_source']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='set_forcing_kernel');frozen=next(n for n in ast.parse(checked(spec['policy']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='surface_flux');check(ast.dump(helper,include_attributes=False)==ast.dump(frozen,include_attributes=False),'exact admitted source helper');i=next(i for i,n in enumerate(original.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='mask' for t in n.targets));j=next(j for j,n in enumerate(kernel.body) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='surface_flux');check(i==j,'same forcing location');restored=copy.deepcopy(kernel);restored.body[j:j+1]=copy.deepcopy(original.body[i:i+3]);check(ast.dump(restored,include_attributes=False)==ast.dump(original,include_attributes=False),'only ice assignments changed')
 paths={};kinds={}
 for declared,case in zip(spec['cases'],parent['cases'],strict=True):
  check(all(case[k]==v for k,v in declared.items()),'declared actual input identity');a=load(case['initial']);initial=a;paths[case['label']]=[a];check(len(a)==172 and all(v.dtype==np.dtype(LD) for v in a.values() if v.dtype.kind=='f'),'exact extended incoming schema')
  for day,row in enumerate(case['steps'],1):
   b=load(row['endpoint']);check(a.keys()==b.keys() and len(b)==172,'full 172 carry')
   for n,v in b.items():
    check(v.dtype==a[n].dtype and v.shape==a[n].shape and np.isfinite(v).all(),'finite preserved schema '+n)
    if v.dtype.kind=='f':check(v.dtype==np.dtype(LD),'no floating downcast '+n)
    if n.startswith('diagnostic_'):check(np.array_equal(v,a[n]),'disabled diagnostics')
   check(b['time']-a['time']==settings['dt_tracer'] and b['itt']==a['itt']+1,'clock');check((int(b['taum1']),int(b['tau']),int(b['taup1']))==(int(a['tau']),int(a['taup1']),int(a['taum1'])),'history rotation');check(int(b['carry_failure_code'])==0 and int(b['carry_failed_iteration'])==-1,'native status');check(np.all(b['salt'][...,int(b['tau'])][a['maskT']]>0),'positive wet salinity')
   for n in ('dxt','dyt','dzt','dzw','xt','yt','maskT','maskU','maskV','maskW','area_t','qnet','qnec','sst_clim','sss_clim','research_heat_mean','research_heat_seasonal','research_salt_mean','research_salt_seasonal','research_wind_mean','research_wind_seasonal'):check(np.array_equal(a[n],b[n]),'fixed input '+n)
   for n in ('research_heat_mean','research_heat_seasonal','research_salt_mean','research_salt_seasonal'):check(np.all(a[n]==0),'zero extra heat/salt scope')
   heat,salt=source(a)
   for n,v in (('forc_temp_surface',heat),('forc_salt_surface',salt)):check(np.allclose(b[n],v,rtol=128*np.finfo(LD).eps,atol=1e-30),'independent source '+n)
   stock=np.maximum(a['temp'][...,-1,int(a['tau'])]-LD(-1.8),0);check(np.all(LD(settings['dt_tracer'])*heat/a['dzt'][-1]>=-stock-500*np.finfo(LD).eps*(abs(stock)+1)),'sensible cooling stock bound');budget=inventory(a,b,settings);local=local_budget(a,b,False);o=projection(b,settings);check(np.allclose(o,load(row['observation'])['values'],rtol=1e-12,atol=1e-12),'64 physical observations');counts={}
   for sample in row['selected_linear_samples']:
    v=load(sample['arrays']);kind=sample['kind'];kinds[kind]=kinds.get(kind,0)+1;counts[kind]=counts.get(kind,0)+1;check(all(x.dtype==np.dtype(LD) and np.isfinite(x).all() for x in v.values()),'saved linear precision');x,rhs=v['solution'],v['rhs']
    if kind=='pressure':
     residual=action(x)-rhs;scale=action(abs(x),True)+abs(rhs);check(np.max(abs(residual-v['residual'])/np.maximum(scale,np.finfo(LD).tiny))<=128*np.finfo(LD).eps,'pressure archive');check(norm(residual)<=max(LD('1e-8'),100*np.finfo(float).eps*norm(rhs)),'original pressure residual');check(np.array_equal(b['dpsi'][2:-2,2:-2,int(b['tau'])],x[2:-2,2:-2]),'actual pressure output')
    else:residual=np.sum(v['matrix']*x[None,:],axis=1,dtype=LD)-rhs;scale=np.sum(abs(v['matrix'])*abs(x)[None,:],axis=1,dtype=LD)+abs(rhs)
    error=np.max(abs(residual)/np.maximum(scale,np.finfo(LD).tiny));check(error<=128*np.finfo(LD).eps,'independent '+kind+' backward error');result['linear_samples'].append(dict(kind=kind,error=float(error),arrays=sample['arrays']))
   check(counts==dict(pressure=1,island=1,TDMA=18),'20 selected systems per step');check(len(row['solver_monitors'])>0,'retained runtime monitors')
   for monitor in row['solver_monitors']:
    if monitor['kind']=='TDMA':check(monitor['minimum_pivot']>0 and monitor['componentwise_backward_error']<=128*np.finfo(LD).eps,'full TDMA runtime bounds')
   result['cases'].append(dict(label=case['label'],day=day,inventory=budget,local_budget=local));paths[case['label']].append(b);a=b
 check(kinds==dict(pressure=4,island=4,TDMA=72),'80 selected systems');a0,a1=paths['baseline'][0],paths['negative'][0];check(a0['time']==a1['time'],'matched incoming clock');incoming=a1['temp'][P+(-1,int(a1['tau']))]-a0['temp'][P+(-1,int(a0['tau']))];check(str(incoming)==crossing['crossing']['temperature_difference'],'same original crossing separation');limit=spec['coupled_response_criterion']['maximum_local_separation_amplification']
 for day in (1,2):
  b0,b1=paths['baseline'][day],paths['negative'][day];check(b0['time']==b1['time'],'matched output clock');outgoing=b1['temp'][P+(-1,int(b1['tau']))]-b0['temp'][P+(-1,int(b0['tau']))];ratio=abs(outgoing/incoming);result['pair_response'].append(dict(day=day,incoming_local_temperature_separation=str(incoming),outgoing_local_temperature_separation=str(outgoing),amplification=float(ratio),limit=limit,passed=bool(ratio<=limit),baseline_local_temperature=str(b0['temp'][P+(-1,int(b0['tau']))]),negative_local_temperature=str(b1['temp'][P+(-1,int(b1['tau']))])))
 result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=S['parent'],coupled_pair_passes=all(r['passed'] for r in result['pair_response']),scope='Actual saved pre172pair, four changedsource calls, no EOS/control reset. Independent128eps source/minwithdrawal, original500epsglobalT/Sinventories/localT, completeweightedobservations and80selectedlinear residuals. FullunsavedTDMAcoveredbyretainedruntime monitors. Bound10 is localtemperature mechanism only, not fullstateconditioning, branchidentity, annualresponse, originalcase repair or seaice/adoption.')
except Exception as e:result.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result.get(k) for k in ('status','coupled_pair_passes','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
