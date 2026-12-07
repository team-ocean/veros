"""Independent extended ordinary trajectories for the prescribed salt pilot."""
import ast,copy,hashlib,json,os,time,traceback,zipfile
from pathlib import Path
from types import SimpleNamespace
try:
 import mpi4py
except ImportError:pass
else:mpi4py.rc.initialize=False
os.environ.update(VEROS_BACKEND='numpy',VEROS_DEVICE='cpu',VEROS_FLOAT_TYPE='float64')
import numpy as np
from annual_extended_native_reference_v2 import ReferenceSolvers,restore_model,install_extended_solvers,LD
B=Path(__file__).resolve().parent;R=B.parents[2];SP=B/'annual-prescribed-salt-wind3-minus-continuation-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-prescribed-salt-wind3-minus-continuation-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',native_calls_requested=0,native_calls_completed=0,AD_calls=0,GPU_calls=0,cases=[],saved_bytes=0,checks=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item;return Path(item['path'])
def check(c,n):report['checks']+=1;assert bool(c),n
def scalar(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,(np.floating,np.integer)):return float(v)
 if isinstance(v,np.bool_):return bool(v)
 raise TypeError(type(v).__name__)
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2,default=scalar)+'\n')
def arrays(name,values):
 p=OUT/(name+'.npz');assert not p.exists()
 with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for k,v in values.items():
   with z.open(k+'.npy','w',force_zip64=True) as f:np.lib.format.write_array(f,np.asarray(v),allow_pickle=False)
 report['saved_bytes']+=p.stat().st_size;check(report['saved_bytes']<=S['budget']['maximum_saved_bytes'],'snapshot cap');return ref(p)
def load(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def functions(path,names):
 nodes=[copy.deepcopy(n) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];check(len(nodes)==len(names),'frozen helper functions');exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),globals())
def payload(state):
 out=dict(state.variables.items())
 for name,d in state.diagnostics.items():
  if name!='snapshot' and getattr(d,'variables',None) is not None:out.update({'diagnostic_'+name+'_'+n:v for n,v in d.variables.items()})
 out.update(carry_failure_code=state._reference_failure_code,carry_failed_iteration=state._reference_failed_iteration);return out
model=None
report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 admission=json.loads(checked(S['first_window_decision']).read_text());check(admission['status']=='verified_first_window' and admission['all_five_groups_pass'],'admitted first window');checked(S['helper']);native=json.loads(checked(S['native']).read_text());verification=json.loads(checked(S['native_verification']).read_text());check(native['status']=='measured_native_annual' and verification['status']=='verified_native_evidence','verified native annual data');original=json.loads(checked(S['annual_parent']).read_text());template=json.loads(checked(S['template']).read_text());settings=native['settings'];config=original['config'];frame=template['original_day_one_frame'];check(settings==original['settings'],'same original settings');from importlib import metadata
 versions={n:metadata.version(n) for n in ('jax','jaxlib','numpy','scipy')};check(versions==native['runtime']['versions'],'same numerical versions')
 for n,h in original['provenance']['source_sha256'].items():
  if n.startswith('veros/'):check(ref(R/n)['sha256']==h,n)
 from veros import runtime_settings
 runtime_settings.update(backend='numpy',device='cpu',float_type='float64',linear_solver='scipy',diskless_mode=True,mpi_comm=None)
 from annual_ice_prescribed_salt_policy_v1 import install
 report['policy']=install(OUT);check(report['policy']['helper']==S['policy'],'same prescribed source');functions(checked(S['inventory_helper']),{'inventory','projection','norm'});functions(checked(S['forcing_helper']),{'forcing'});report.update(runtime=dict(versions=versions,mantissa_bits=np.finfo(LD).nmant,itemsize=np.dtype(LD).itemsize,CPU_affinity=sorted(os.sched_getaffinity(0))),native=S['native'],origin_native=S['controlled_input']['initial'],controlled_input=S['controlled_input'],resume_input=S['resume_checkpoint'],predecessor=S['predecessor'],predecessor_verification=S['predecessor_verification'],parameters=S['controlled_input']['parameters']);check(np.finfo(LD).nmant==63,'private extended reference precision')
 solvers=ReferenceSolvers(checked(S['GPU_operator']));island=install_extended_solvers(solvers);predecessor=json.loads(checked(S['predecessor']).read_text());preproof=json.loads(checked(S['predecessor_verification']).read_text());check(preproof['status']=='verified_prefix' and preproof['verified_through_day']==120 and preproof['parent']==S['predecessor'],'independently verified prefix');check(predecessor['final_checkpoint']==S['resume_checkpoint'] and predecessor['controlled_input']==S['controlled_input'],'exact day120 restart and controls');model,observer,callback=restore_model(checked(frame['arrays']),'baseline',frame,settings,config,solvers,LD);state=model.state;a=load(S['resume_checkpoint']);check(set(a)==set(payload(state)) and len(a)==172,'full incoming172carry')
 with state.variables.unlock():state.variables.update({n:a[n].astype(LD) if a[n].dtype.kind=='f' else a[n].copy() for n in state.variables.fields()})
 for name,d in state.diagnostics.items():
  if name!='snapshot' and getattr(d,'variables',None) is not None:
   with d.variables.unlock():d.variables.update({n:a['diagnostic_'+name+'_'+n].astype(LD) if a['diagnostic_'+name+'_'+n].dtype.kind=='f' else a['diagnostic_'+name+'_'+n].copy() for n in d.variables.fields()})
 for n in ('failure_code','failed_iteration'):setattr(state,'_reference_'+n,a['carry_'+n].copy())
 check(all(np.array_equal(np.asarray(v).astype(a[n].dtype),a[n]) for n,v in payload(state).items()),'lossless promotion of actual controlled native input');p=load(S['controlled_input']['parameters']);check(set(p)=={'K_iso_0','kappaH_0'},'same two physical parameters');state._settings=state.settings._with_parameters({n:v.astype(LD) for n,v in p.items()})
 for n in ('research_heat_mean','research_heat_seasonal','research_salt_mean','research_salt_seasonal'):check(np.all(getattr(state.variables,n)==0),'zero extra heat/salt scope')
 initial={n:np.asarray(v).copy() for n,v in payload(state).items()};report['initial_extended']=arrays('initial-extended',initial);report['island_sha256']=hashlib.sha256(island.encode()).hexdigest();report['callback_sha256']=hashlib.sha256(callback.encode()).hexdigest();report['checkpoints']=[];journal=OUT/'journal.jsonl';check(not journal.exists(),'new journal');native_rows={r['day']:r for r in (json.loads(x) for x in checked(native['journal']).read_text().splitlines())};wet=initial['maskT'][...,-1].copy();wet[:2]=wet[-2:]=False;wet[:,:2]=wet[:,-2:]=False;mw=initial['maskW'].copy();mw[:2]=mw[-2:]=False;mw[:,:2]=mw[:,-2:]=False;mw[...,-1]=False;observations=[];P=(14,6)
 check(report['runtime']==predecessor['runtime'] and report['island_sha256']==predecessor['island_sha256'] and report['callback_sha256']==predecessor['callback_sha256'],'same reference runtime and numerical callbacks');report.update(stage='ordinary_wind_continuation',start_day=120,last_day=120);save()
 for day in range(121,361):
  before={n:np.asarray(v).copy() for n,v in payload(state).items()};check(report['native_calls_requested']<240,'240call continuation cap');report['native_calls_requested']+=1;model.step(state);report['native_calls_completed']+=1;after=payload(state);check(after.keys()==before.keys() and len(after)==172,'full output carry')
  for n,v in after.items():
   v=np.asarray(v);check(v.dtype==before[n].dtype and v.shape==before[n].shape and np.isfinite(v).all(),'finite same-shaped typed reference '+n)
   if v.dtype.kind=='f':check(v.dtype==np.dtype(LD),'no floating downcast '+n)
  check(state._solver_residual_ok and int(state._reference_failure_code)==0 and int(state._reference_failed_iteration)==-1,'reference solver/status');check(after['time']-before['time']==settings['dt_tracer'] and after['itt']==before['itt']+1,'daily clock');check((int(after['taum1']),int(after['tau']),int(after['taup1']))==(int(before['tau']),int(before['taup1']),int(before['taum1'])),'history rotation');check(np.all(after['salt'][...,int(after['tau'])][initial['maskT']]>0),'positive wet salinity');budget=inventory(before,after,settings);old=forcing(before);dt=LD(settings['dt_tracer']);h=before['dzt'][-1];temperature=before['temp'][...,-1,int(before['tau'])];stock=np.maximum(temperature-LD(-1.8),0)*h;heat=np.where(old['raw']<0,-np.minimum(stock,np.maximum(-old['raw']*dt,0))/dt,old['raw']);salt=old['rawsalt'];check(np.allclose(after['forc_temp_surface'],heat,rtol=128*np.finfo(LD).eps,atol=1e-30),'independent reference heat cap');check(np.allclose(after['forc_salt_surface'],salt,rtol=128*np.finfo(LD).eps,atol=1e-30),'independent prescribed salt');check(np.all(dt*heat/h>=-np.maximum(temperature-LD(-1.8),0)-128*np.finfo(LD).eps*(abs(temperature)+1)),'isolated cooling stock')
  for monitor in solvers.records:
   if monitor['kind']=='TDMA':check(monitor['minimum_pivot']>0 and monitor['componentwise_backward_error']<=128*np.finfo(LD).eps,'runtime fullTDMA bounds')
  obs=np.asarray(observer.observe(SimpleNamespace(variables=state.variables)));check(obs.dtype==np.dtype(LD) and np.isfinite(obs).all(),'extended complete observation');check(np.allclose(obs,projection(after,settings),rtol=1e-12,atol=1e-12),'independent physical observation');observations.append(obs.copy());native_obs=np.asarray(native_rows[day]['observations']);comparison=bool(np.allclose(obs,native_obs,rtol=1e-10,atol=1e-9));nsqr=before['Nsqr'][...,int(before['tau'])];rawcool=(old['raw']<0)&wet;limited=rawcool&(stock/dt<-old['raw']);empty=rawcool&(temperature<=LD(-1.8));oldice=old['ice']&wet;eligible=old['eligible']&wet;convection=(nsqr<0)&mw
  witness=dict(temperature_before=temperature,salinity_before=before['salt'][...,-1,int(before['tau'])],Nsqr_before=nsqr,time_before=before['time'],iteration_before=before['itt'],heat_flux=after['forc_temp_surface'],salt_flux=after['forc_salt_surface'],observations=obs,cooling=np.packbits(rawcool),capacity_limited=np.packbits(limited),empty_capacity=np.packbits(empty),old_ice=np.packbits(oldice),eligible=np.packbits(eligible),convection=np.packbits(convection))
  for n in ('temp','dtemp'):
   witness['before_point_'+n]=before[n][P];witness['after_point_'+n]=np.asarray(after[n])[P]
  for n in ('dtemp_iso','dtemp_vmix'):witness['after_point_'+n]=np.asarray(after[n])[P]
  for label,fields in [('before',before),('after',after)]:
   for n in ('tau','taum1','taup1'):witness[label+'_'+n]=fields[n]
  source_ref=arrays('source-'+str(day),witness);samples=[dict(kind=s['kind'],arrays=arrays('linear-'+str(day)+'-'+str(k),{n:v for n,v in s.items() if n!='kind'})) for k,s in enumerate(solvers.samples)];row=dict(day=day,source=source_ref,inventory=budget,solver_monitors=copy.deepcopy(solvers.records),selected_linear_samples=samples,maximum_baseline_observation_difference=float(np.max(abs(obs-native_obs))),baseline_observation_comparison=comparison)
  if day in (121,150,180,210,239,240,270,300,330,359,360):
   checkpoint=arrays('checkpoint-'+str(day),after);report['checkpoints'].append(dict(day=day,arrays=checkpoint));row['checkpoint']=checkpoint
  with journal.open('a') as f:f.write(json.dumps(row,default=scalar)+'\n')
  report['last_day']=day;report['last_primal_difference']=row['maximum_baseline_observation_difference'];report['journal_progress_path']=str(journal);save();solvers.records.clear();solvers.samples.clear()
 check(report['native_calls_completed']==240,'completed continuation');report.update(status='measured',stage='wind_day360_complete',journal=ref(journal),observations=arrays('daily-observations',dict(values=np.stack(observations))),final_checkpoint=report['checkpoints'][-1]['arrays'],scope='Days 121 through 360 of one original-radius wind path, restarted without loss from its independently verified full 172-field day-120 checkpoint. First-window five-group comparison admits this continuation. Daily source, observations and physical monitors retained. Differences from native baseline describe the perturbation, not perturbed primal accuracy. Independent saved audit and full-year paired comparison required. No two-radius, Taylor, reverse or fitting acceptance.')
except Exception as ex:
 report.update(status='failed',error=f'{type(ex).__name__}: {ex}',traceback=traceback.format_exc())
 if model is not None:
  try:
   report['failed_carry']=arrays('failed-carry',payload(model.state))
   if 'before' in globals():report['failed_before']=arrays('failed-before',before)
  except Exception as other:report['failed_archive_error']=str(other)
finally:save()
print(json.dumps({n:report.get(n) for n in ('status','stage','seconds','native_calls_completed','error')}),flush=True)
if report['status']!='measured':raise SystemExit(1)
