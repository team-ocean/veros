"""Independent saved-data verification of the first extended annual prefix."""
import ast,copy,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'annual-prescribed-salt-year-baseline-prefix-saved-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-prescribed-salt-year-baseline-prefix-saved-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble;P=(0,0);result=dict(status='running',checks=0,model_calls=0,AD_calls=0,GPU_calls=0,days=[],linear_samples=[],sampled_inventories=[],checkpoint_observations=[],branch_differences={n:0 for n in ('cooling','capacity_limited','empty_capacity','old_ice','eligible','convection')})
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):assert ref(i['path'])==i;return Path(i['path'])
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(c,n):result['checks']+=1;assert bool(c),n
def functions(path,names):
 nodes=[copy.deepcopy(n) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];check(len(nodes)==len(names),'frozen independent functions');exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),globals())
def action(value,absolute=False):
 out=np.zeros(shape,dtype=LD)
 for k,(di,dj) in enumerate(operator['offsets']):
  for i in range(shape[0]):
   if 0<=i+di<shape[0]:
    start,stop=max(0,-int(dj)),min(shape[1],shape[1]-int(dj));c=operator['diagonal_'+str(k)][i,start:stop].astype(LD);out[i,start:stop]+=(abs(c) if absolute else c)*value[i+di,start+dj:stop+dj]
 return out
try:
 parent=json.loads(checked(S['parent']).read_text());spec=json.loads(checked(parent['specification']).read_text());checked(spec['producer']);checked(spec['helper']);native=json.loads(checked(spec['native']).read_text());native_verification=json.loads(checked(spec['native_verification']).read_text());check(parent['status']=='measured' and parent['native_calls_requested']==parent['native_calls_completed']==120 and parent['AD_calls']==parent['GPU_calls']==0,'complete120call prefix');check(native_verification['status']=='verified_native_evidence','verified native evidence');guard=json.loads(checked(S['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean reference guard');settings=native['settings'];functions(checked(spec['inventory_helper']),{'inventory','projection','norm'});functions(checked(S['budget_helper']),{'local_budget'});base=load(parent['initial_extended']);original=load(parent['initial_native']);check(base.keys()==original.keys() and len(base)==172,'complete actual input')
 for n,v in base.items():
  check(v.shape==original[n].shape and np.array_equal(v.astype(original[n].dtype),original[n]),'lossless original native input promotion '+n)
  if v.dtype.kind=='f':check(v.dtype==np.dtype(LD),'complete extended input dtype '+n)
 check(parent['policy']['helper']==native['policy']['helper'],'same source helper');check(ast.dump(ast.parse(checked(parent['policy']['source']).read_text()),include_attributes=False)==ast.dump(ast.parse(checked(native['policy']['source']).read_text()),include_attributes=False),'same actual forcing source');operator=load(spec['GPU_operator']);shape=operator['boundary_mask'].shape;check(parent['runtime']['mantissa_bits']==63,'declared reference precision');check(load(parent['parameters']).keys()=={'K_iso_0','kappaH_0'},'same settings parameters');frames={0:base}
 for row in parent['checkpoints']:
  a=load(row['arrays']);check(a.keys()==base.keys() and len(a)==172,'full extended checkpoint')
  for n,v in a.items():check(v.shape==base[n].shape and v.dtype==base[n].dtype and np.isfinite(v).all(),'finite checkpoint schema '+n)
  check(int(a['itt'])==360+row['day'] and a['time']==base['time']+row['day']*settings['dt_tracer'],'checkpoint clock');check(int(a['carry_failure_code'])==0 and int(a['carry_failed_iteration'])==-1,'checkpoint native status');check(np.all(a['salt'][...,int(a['tau'])][base['maskT']]>0),'checkpoint positive wet salinity');obs=projection(a,settings);result['checkpoint_observations'].append(dict(day=row['day'],observations=[str(v) for v in obs]))
  if row['day'] in (1,119,120):frames[row['day']]=a
 for day in (1,120):result['sampled_inventories'].append(dict(day=day,inventory=inventory(frames[day-1],frames[day],settings)))
 rows=[json.loads(x) for x in checked(parent['journal']).read_text().splitlines()];check([x['day'] for x in rows]==list(range(1,121)),'complete daily chronology');native_rows={x['day']:x for x in (json.loads(s) for s in checked(native['journal']).read_text().splitlines())};allobs=load(parent['observations'])['values'];check(allobs.shape==(120,64) and allobs.dtype==np.dtype(LD),'lossless extended daily observations');wet=base['maskT'][...,-1].copy();wet[:2]=wet[-2:]=False;wet[:,:2]=wet[:,-2:]=False;mw=base['maskW'].copy();mw[:2]=mw[-2:]=False;mw[:,:2]=mw[:,-2:]=False;mw[...,-1]=False;kinds={};maximum_primal=LD(0)
 for row in rows:
  day=row['day'];a=load(row['source']);gpu=load(native_rows[day]['source']);check(all(np.isfinite(v).all() for v in a.values()),'finite daily saved witness');check(a['time_before']==base['time']+(day-1)*settings['dt_tracer'] and int(a['iteration_before'])==359+day,'daily input clock');T,Salt=a['temperature_before'],a['salinity_before'];phase=a['time_before']%(360*86400.);month=int(phase//(30*86400.));w=(phase-month*30*86400.)/(30*86400.);cl={n:(1-w)*base[n][...,month]+w*base[n][...,(month+1)%12] for n in ('qnet','qnec','sst_clim','sss_clim')};raw=(cl['qnet']+cl['qnec']*(cl['sst_clim']-T))*base['maskT'][...,-1]/3991.86795711963/settings['rho_0'];dt=LD(settings['dt_tracer']);h=base['dzt'][-1];stock=np.maximum(T-LD(-1.8),0)*h;heat=np.where(raw<0,-np.minimum(stock,np.maximum(-raw*dt,0))/dt,raw);salt=LD(1./(30*86400.))*(cl['sss_clim']-Salt)*base['maskT'][...,-1]*h;check(np.allclose(a['heat_flux'],heat,rtol=128*np.finfo(LD).eps,atol=1e-30),'independent complete LPheat source');check(np.allclose(a['salt_flux'],salt,rtol=128*np.finfo(LD).eps,atol=1e-30),'independent complete LPsalt source');check(np.all(dt*heat/h>=-np.maximum(T-LD(-1.8),0)-128*np.finfo(LD).eps*(abs(T)+1)),'isolated cooling stock')
  predicates=dict(cooling=(raw<0)&wet,capacity_limited=(raw<0)&(stock/dt<-raw)&wet,empty_capacity=(raw<0)&(T<=LD(-1.8))&wet,old_ice=(T*base['maskT'][...,-1]<LD(-1.8))&(raw<0)&wet,eligible=(T>=LD(-1.8))&wet,convection=(a['Nsqr_before']<0)&mw);differences={}
  for n,pred in predicates.items():
   check(np.array_equal(np.unpackbits(a[n],count=pred.size).reshape(pred.shape).astype(bool),pred),'independent LPpredicate '+n);different=int(np.unpackbits(np.bitwise_xor(a[n],gpu[n])).sum());differences[n]=different;result['branch_differences'][n]+=different
  # Synthetic 1x1 containers preserve the original point-column budget arithmetic.
  before=dict(temp=a['before_point_temp'][None,None],dtemp=a['before_point_dtemp'][None,None],tau=a['before_tau'],taum1=a['before_taum1'],taup1=a['before_taup1']);after=dict(temp=a['after_point_temp'][None,None],dtemp=a['after_point_dtemp'][None,None],tau=a['after_tau'],taum1=a['after_taum1'],taup1=a['after_taup1'],dtemp_iso=a['after_point_dtemp_iso'][None,None],dtemp_vmix=a['after_point_dtemp_vmix'][None,None]);local=local_budget(before,after);obs=a['observations'];check(obs.dtype==np.dtype(LD) and np.array_equal(obs,allobs[day-1]),'lossless daily observation series');check(np.allclose(obs,np.asarray(native_rows[day]['observations']),rtol=1e-10,atol=1e-9),'original daily native/reference primal criterion');difference=np.max(abs(obs-np.asarray(native_rows[day]['observations'])));maximum_primal=max(maximum_primal,difference);check(row['native_observation_criterion_passed'] and np.isclose(float(difference),row['maximum_primal_observation_difference'],rtol=1e-12,atol=1e-15),'independent producer comparison')
  if day in (1,120):
   b=frames[day];b0=frames[day-1];check(np.array_equal(a['temperature_before'],b0['temp'][...,-1,int(b0['tau'])]),'fullstate input witness');check(np.array_equal(a['heat_flux'],b['forc_temp_surface']) and np.array_equal(a['salt_flux'],b['forc_salt_surface']),'fullstate output source');check(np.allclose(obs,projection(b,settings),rtol=1e-12,atol=1e-12),'independent full observation projection')
  counts={}
  for sample in row['selected_linear_samples']:
   v=load(sample['arrays']);kind=sample['kind'];counts[kind]=counts.get(kind,0)+1;kinds[kind]=kinds.get(kind,0)+1;check(all(x.dtype==np.dtype(LD) and np.isfinite(x).all() for x in v.values()),'complete linear sample precision');x,rhs=v['solution'],v['rhs']
   if kind=='pressure':
    residual=action(x)-rhs;scale=action(abs(x),True)+abs(rhs);check(np.max(abs(residual-v['residual'])/np.maximum(scale,np.finfo(LD).tiny))<=128*np.finfo(LD).eps,'independent archived pressure residual');check(norm(residual)<=max(LD('1e-8'),100*np.finfo(float).eps*norm(rhs)),'original pressure physical residual')
    if day in (1,120):check(np.array_equal(frames[day]['dpsi'][2:-2,2:-2,int(frames[day]['tau'])],x[2:-2,2:-2]),'actual fullstate pressure output')
   else:residual=np.sum(v['matrix']*x[None,:],axis=1,dtype=LD)-rhs;scale=np.sum(abs(v['matrix'])*abs(x)[None,:],axis=1,dtype=LD)+abs(rhs)
   backward=np.max(abs(residual)/np.maximum(scale,np.finfo(LD).tiny));check(backward<=128*np.finfo(LD).eps,'independent '+kind+' backward error');result['linear_samples'].append(dict(kind=kind,error=float(backward),arrays=sample['arrays']))
  check(counts==dict(pressure=1,island=1,TDMA=18),'all20selected daily systems');check(row['solver_monitors'],'retained runtime monitors')
  for monitor in row['solver_monitors']:
   if monitor['kind']=='TDMA':check(monitor['minimum_pivot']>0 and monitor['componentwise_backward_error']<=128*np.finfo(LD).eps,'full TDMA runtime bounds')
  for n,m in row['inventory'].items():check(abs(m['residual'])<=m['bound'],'recorded global inventory '+n)
  result['days'].append(dict(day=day,maximum_primal_difference=float(difference),maximum_surface_temperature_difference=float(np.max(abs(T-gpu['temperature_before']))),branch_differences=differences,local_budget=local))
 check(kinds==dict(pressure=120,island=120,TDMA=2160),'all2400selected linear systems');check(parent['final_checkpoint']==next(x['arrays'] for x in parent['checkpoints'] if x['day']==120),'exact complete restart endpoint');result.update(status='verified_prefix',producer=ref(__file__),specification=ref(SP),parent=S['parent'],verified_through_day=120,maximum_primal_observation_difference=float(maximum_primal),all_daily_primal_checks_pass=True,full_year_complete=False,scope='Only first120baseline days. Independent sources, native/reference daily observation comparisons, localTcolumns and2400selectedlinear systems reconstructed; complete global inventories independently reconstructed at0/1 and119/120, otherglobalinventories are frozen-source runtime monitors. Source/convection native-reference branch differences are diagnostics, not originalbranchgate clearance. No modelADaccuracy, FD/Taylor/reverse or inference acceptance. Day120full172checkpoint is eligible for bounded continuation.')
except Exception as ex:result.update(status='failed',error=f'{type(ex).__name__}: {ex}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result.get(k) for k in ('status','verified_through_day','maximum_primal_observation_difference','seconds','error')}))
if result['status']!='verified_prefix':raise SystemExit(1)
