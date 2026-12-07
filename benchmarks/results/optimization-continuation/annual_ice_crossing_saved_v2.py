"""Independent ice-margin, forcing and thermal-budget reconstruction."""
import ast,copy,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'annual-ice-crossing-saved-v2-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-ice-crossing-saved-v2.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble;P=(14,6);report=dict(status='running',checks=0,native_calls=0,AD_calls=0,GPU_calls=0,days=[])
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item;return Path(item['path'])
def load(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(c,n):report['checks']+=1;assert bool(c),n

def forcing(a):
 t=int(a['tau']);time=a['time'];month=int((time%(360*86400.))//(30*86400.));nextmonth=(month+1)%12;w=(time%(360*86400.)-month*30*86400.)/(30*86400.);v={n:(1-w)*initial[n][...,month]+w*initial[n][...,nextmonth] for n in ('qnet','qnec','sst_clim','sss_clim')};temp=a['temp'][...,-1,t];wet=a['maskT'][...,-1]
 raw=(v['qnet']+v['qnec']*(v['sst_clim']-temp))*wet/3991.86795711963/settings['rho_0'];ice=(temp*wet< -1.8)&(raw<0);eligible=wet&(temp>=-1.8)
 rawsalt=LD(1.0/(30*86400.))*(v['sss_clim']-a['salt'][...,-1,t])*wet*a['dzt'][-1]
 seasonal=np.cos(2*np.pi*time/(360*86400.));weights=a['area_t']*eligible;weights=weights.copy();weights[:2]=weights[-2:]=0;weights[:,:2]=weights[:,-2:]=0
 def balanced(name):
  flux=(a['research_'+name+'_mean']+seasonal*a['research_'+name+'_seasonal'])*wet;mean=np.sum(flux*weights)/max(np.sum(weights),1);return np.where(eligible,flux-mean,0)
 total=np.where(ice,0,raw)+balanced('heat')/3991.86795711963/settings['rho_0'];salt=np.where(ice,0,rawsalt)+balanced('salt')
 return dict(raw=raw,rawsalt=rawsalt,heat=total,salt=salt,ice=ice,eligible=eligible,qnet=v['qnet'],qnec=v['qnec'],sst=v['sst_clim'])

def local_budget(a,b,packed=False):
 t0,old,t1=int(a['tau']),int(a['taum1']),int(b['tau']);dt=LD(settings['dt_tracer'])
 def field(x,name):return x['point_'+name] if packed else x[name][P]
 first=a['temp'][P+(slice(None),t0)].astype(LD);last=b['temp'][P+(slice(None),t1)].astype(LD)
 current=b['dtemp'][P+(slice(None),t0)].astype(LD);previous=a['dtemp'][P+(slice(None),old)].astype(LD)
 terms=dict(advection=dt*((LD(1.5)+LD(settings['AB_eps']))*current-(LD(.5)+LD(settings['AB_eps']))*previous),horizontal=dt*field(b,'dtemp_hmix') if settings['enable_hor_diffusion'] or settings['enable_biharmonic_mixing'] else np.zeros_like(first),neutral_skew=dt*field(b,'dtemp_iso'),vertical_surface=dt*field(b,'dtemp_vmix'))
 change=last-first;residual=change-sum(terms.values());bound=500*np.finfo(first.dtype).eps*(abs(first)+abs(last)+sum(abs(x) for x in terms.values())+1)
 check(np.all(abs(residual)<=bound),'independent local staged temperature budget')
 return dict(temperature_before=str(first[-1]),temperature_after=str(last[-1]),surface_change=str(change[-1]),terms={n:str(v[-1]) for n,v in terms.items()},surface_residual=str(residual[-1]),surface_bound=str(bound[-1]),column_maximum_absolute_residual=float(np.max(abs(residual))))

def complete_last_budget(b):
 # Before the final rotation, current advection was stored at the eventual taum1 slot.
 a=dict(b);a['tau']=b['taum1'];a['taum1']=b['taup1'];return local_budget(a,b,False)

def profiles(a):
 t=int(a['tau']);lon=(initial['xt'][2:-2]+180)%360-180;lat=initial['yt'][2:-2];north=(lon[:,None]>-80)&(lon[:,None]<20)&(lat[None,:]>15)&(lat[None,:]<65);south=np.broadcast_to((lat[None,:]>-65)&(lat[None,:]<-30),north.shape);volume=a['area_t'][2:-2,2:-2,None]*a['dzt']*a['maskT'][2:-2,2:-2];out=[]
 for region in (north,south):
  weights=volume*region[...,None];denominator=np.maximum(np.sum(weights,axis=(0,1)),1)
  for name,scale in (('temp',.05),('salt',.02)):out.append(np.sum(a[name][2:-2,2:-2,:,t]*weights,axis=(0,1))/denominator/scale)
 return np.concatenate(out)

try:
 parent=json.loads(checked(S['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text());checked(primary['producer']);checked(primary['helper']);guard=json.loads(checked(S['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean replay guard');check(parent['status']=='measured' and parent['native_calls_completed']==parent['native_calls_requested']==21 and parent['AD_calls']==0,'complete21day replay')
 predecessor=json.loads(checked(primary['predecessor']).read_text());proof=json.loads(checked(primary['predecessor_verification']).read_text());check(proof['status']=='verified' and proof['parent']==primary['predecessor'],'verified exact predecessor');checkpoint=next(c for c in predecessor['checkpoints'] if c['step']==150);check(checkpoint['arrays']==primary['resume_checkpoint'],'exact day150restart');initial=load(primary['resume_checkpoint']);restored=load(parent['initial']);check(len(restored)==172 and initial.keys()==restored.keys() and all(np.array_equal(initial[n],restored[n]) and initial[n].dtype==restored[n].dtype for n in initial),'all172initial fields restored exactly')
 check(parent['source_runtime']==predecessor['source_runtime'],'same source/runtime');check(parent['island_variant']['sha256']==predecessor['island_variant']['sha256'] and parent['callback_variant']['sha256']==predecessor['callback_variant']['sha256'],'unchanged callbacks/solver source');checked(parent['island_variant']);checked(parent['callback_variant'])
 original=json.loads(checked(primary['annual_parent']).read_text());settings=original['settings'];check(not settings['enable_tempsalt_sources'] and not settings['enable_hor_diffusion'] and not settings['enable_biharmonic_mixing'],'declared thermal source scope');preflight=json.loads(checked(primary['preflight_verification']).read_text());path=checked(preflight['producer']);nodes=[copy.deepcopy(n) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='inventory'];check(len(nodes)==1,'independent frozen inventory');scope=dict(np=np,LD=LD,check=check);exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),scope)
 archived={r['step']:r for r in (json.loads(line) for line in checked(predecessor['journal']).read_text().splitlines())};rows=[json.loads(line) for line in checked(parent['journal']).read_text().splitlines()];check([r['step'] for r in rows]==list(range(151,172)),'exact21input days');surface=initial['maskT'][...,-1].copy();surface[:2]=surface[-2:]=False;surface[:,:2]=surface[:,-2:]=False
 for row in rows:
  a,b=load(row['thermal_pre']),load(row['thermal_post']);check(int(b['itt'])==int(a['itt'])+1 and b['time']-a['time']==settings['dt_tracer'],'native clock');check(int(b['tau'])==int(a['taup1']) and int(b['taum1'])==int(a['tau']) and int(b['taup1'])==int(a['taum1']),'history rotation');check(all(np.isfinite(v).all() for v in list(a.values())+list(b.values())),'finite thermal frames')
  for name in ('temp','salt','dtemp','dsalt'):check(a[name].dtype==b[name].dtype==np.dtype(LD),'lossless thermal precision')
  physical=scope['inventory'](a,b,settings)
  for name in physical:
   for key,value in physical[name].items():check(np.isclose(value,row['physical_inventory'][name][key],rtol=1e-12,atol=1e-8),'independent inventory monitor')
  f=forcing(a)
  for name,pred in [('forc_temp_surface',f['heat']),('forc_salt_surface',f['salt'])]:check(np.allclose(b[name],pred,rtol=128*np.finfo(LD).eps,atol=1e-30),'independent complete surface forcing '+name)
  with np.load(checked(row['branch_observations']),allow_pickle=False) as now,np.load(checked(archived[row['step']]['branch_observations']),allow_pickle=False) as old:
   for name in ('ice','eligible'):
    current=np.unpackbits(now[name],count=surface.size).reshape(surface.shape).astype(bool);prior=np.unpackbits(old[name],count=surface.size).reshape(surface.shape).astype(bool);check(np.array_equal(current[surface],f[name][surface]) and np.array_equal(current[surface],prior[surface]),'independent ownedwet branch '+name)
   check(np.array_equal(now['observations'],old['observations']),'bitwise archived observations');calculated=profiles(b);check(np.array_equal(calculated,now['observations'][:len(calculated)]),'independent temperature/salinity profile replay')
  budget=local_budget(a,b,True);t=int(a['tau']);report['days'].append(dict(input_step=row['step'],temperature_before=str(a['temp'][P+(-1,t)]),margin_before=str(a['temp'][P+(-1,t)]-LD(-1.8)),ice_before=bool(f['ice'][P]),raw_heat_flux=str(f['raw'][P]),masked_heat_flux=str(f['heat'][P]),budget=budget))
 baseline=load(parent['final_checkpoint']['arrays']);pre172=load(parent['prestep172_thermal']);check(len(baseline)==172 and all(np.array_equal(pre172[n],baseline[n]) for n in ('tau','taum1','taup1','time','itt','temp','salt','dtemp','dsalt')),'complete finalcarry matches pre172thermal state');negative_report=json.loads(checked(primary['negative_failure']).read_text());negative_proof=json.loads(checked(primary['negative_failure_verification']).read_text());check(negative_proof['status']=='verified' and negative_proof['parent']==primary['negative_failure'],'retained negative branchfailure');negative=load(negative_report['failed_current_carry']);check(baseline['time']==negative['time'] and int(baseline['itt'])==int(negative['itt']),'exact crossing clock');check(parent['source_runtime']==negative_report['source_runtime'],'same baseline/negative source/runtime')
 fb,fn=forcing(baseline),forcing(negative);t=int(baseline['tau']);tb=baseline['temp'][P+(-1,t)];tn=negative['temp'][P+(-1,int(negative['tau']))];threshold=LD(-1.8);check(tb<threshold<tn and fb['raw'][P]<0 and fn['raw'][P]<0,'temperaturethreshold crossing with consuming heat on both paths');check(fb['ice'][P] and not fn['ice'][P],'independent day172ice switch')
 last_baseline=complete_last_budget(baseline);last_negative=complete_last_budget(negative);surface_change_difference=LD(last_negative['surface_change'])-LD(last_baseline['surface_change']);terms_difference={n:str(LD(last_negative['terms'][n])-LD(last_baseline['terms'][n])) for n in last_baseline['terms']}
 raw_at_threshold=(fb['qnet'][P]+fb['qnec'][P]*(fb['sst'][P]-threshold))/3991.86795711963/settings['rho_0'];check(raw_at_threshold<0,'finite cooling at switching threshold');impulse=LD(settings['dt_tracer'])*(fn['heat'][P]-fb['heat'][P])/baseline['dzt'][-1]
 report.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=S['parent'],crossing=dict(cell=list(P),input_step=172,baseline_temperature=str(tb),negative_temperature=str(tn),threshold_native_binary64_promoted=str(threshold),baseline_margin=str(tb-threshold),negative_margin=str(tn-threshold),temperature_difference=str(tn-tb),baseline_raw_heat_flux=str(fb['raw'][P]),negative_raw_heat_flux=str(fn['raw'][P]),baseline_applied_heat_flux=str(fb['heat'][P]),negative_applied_heat_flux=str(fn['heat'][P]),raw_flux_at_threshold=str(raw_at_threshold),isolated_surface_forcing_difference_K_per_day=str(impulse),forcing_increment_over_temperature_difference=float(abs(impulse/(tn-tb))),baseline_surface_salt_flux=str(fb['salt'][P]),negative_surface_salt_flux=str(fn['salt'][P])),latest_completed_step=dict(baseline=last_baseline,negative=last_negative,temperature_increment_difference=str(surface_change_difference),term_differences=terms_difference),baseline_complete=parent['final_checkpoint']['arrays'],negative_complete=negative_report['failed_current_carry'],decision='Exactbaseline replay and independent forcing/budget reconstruction verify a true scalar temperature-threshold crossing in the recorded model. Both unmasked fluxes cool; the simple ice switch suppresses cooling only on the baseline. Its finite forcing jump is not a changed heat-sign predicate. No unique attribution of the upstream wind-induced temperature difference or neutralbranch identity follows. Original revisedbranch/Taylor failures remain; the rejected path was not advanced.',scope='21baseline nativecalls in producer; this saved verifier has zero model/AD/GPUcalls. All daily T/S inventories, surfaceforcing, ownedice/eligibility and T/S profile replay independently reconstructed. Convection/remaining transport observation agreement uses frozen-source runtime monitors and archived arrays. Local stagedTbudgets at the crossing independently recover both saved states. Isolated surfaceforcing impulse is not a fullmodel forecast or global physicalice claim.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ('status','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
