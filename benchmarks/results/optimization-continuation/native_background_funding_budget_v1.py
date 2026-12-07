"""Saved-state physical-energy budget for the funding resolution discrepancy."""
from pathlib import Path
import hashlib,json,time,traceback
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'native-background-funding-budget-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-background-funding-budget-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,native_steps=0,AD_calls=0)
def ref(p):
 p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(value,name):
 result['checks']+=1;assert bool(value),name
def plain(x):
 if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
 if isinstance(x,list):return [plain(v) for v in x]
 if isinstance(x,np.ndarray):return x.astype(float).tolist()
 if isinstance(x,np.generic):return float(x)
 return x
try:
 checked(SPEC['producer']);coarse=json.loads(checked(SPEC['coarse']).read_text());fine=json.loads(checked(SPEC['fine']).read_text());proof=json.loads(checked(SPEC['verification']).read_text());check(proof['status']=='verified' and proof['physical_pairs']==88 and not proof['paired_time_resolution_pass'],'verified physical resolution failure');coarse_proof=json.loads(checked(SPEC['coarse_verification']).read_text());check(coarse_proof['forward_original_funding_products_admitted'],'coarse physical and cumulative products verified')
 base=read(coarse['baseline']['initial']);rho=LD(coarse['settings']['rho_0']);width=base['dzw'].astype(LD).copy();width[-1]/=2;wv=base['area_t'][2:4,2:4].astype(LD)[...,None]*width;eps=LD(np.finfo(float).eps)
 def energy(state):return rho*np.sum(state['tke'][2:4,2:4,:,int(state['tau'])].astype(LD)*wv)
 def budget(raw,row):
  settings=raw['settings'];dt=LD(settings['dt_mom']);a=read(row['initial']);initial=energy(a);totals=dict(work=LD(0),source=LD(0),heat=LD(0),transport=LD(0));out=[]
  for item in row['states']:
   b=read(item);t0,t1=int(a['tau']),int(b['tau']);nmid=.5*(a['Nsqr'][2:4,2:4,:,t0].astype(LD)+b['Nsqr'][2:4,2:4,:,t1].astype(LD));k=b['kappaM'][2:4,2:4].astype(LD);gamma=LD(settings['c_eps'])*np.sqrt(nmid/2);mean=b['tke_diss'][2:4,2:4].astype(LD)/gamma
   flux=LD(settings['alpha_tke'])*.5*(k[...,1:]+k[...,:-1])*(mean[...,1:]-mean[...,:-1])/b['dzt'][1:].astype(LD);imported=np.zeros_like(mean);imported[...,:-1]+=flux/width[:-1];imported[...,1:]-=flux/width[1:]
   check(abs(np.sum(imported*wv))<=500*eps*np.sum(abs(imported*wv)),'conservative physical transport')
   values=dict(work=dt*rho*np.sum(k[...,:3]*nmid[...,:3]*wv[...,:3]),source=dt*rho*np.sum(b['K_diss_v'][2:4,2:4].astype(LD)*wv),heat=dt*rho*np.sum(b['tke_diss'][2:4,2:4].astype(LD)*wv),transport=dt*rho*np.sum(imported*wv))
   for name,value in values.items():totals[name]+=value
   remaining=energy(b);residual=initial+totals['source']+totals['transport']-remaining-totals['work']-totals['heat'];out.append(dict(time=LD(b['time']),**totals,remaining=remaining,residual=residual,initial=initial));a=b
  return out
 coarse_rows=[coarse['baseline'],next(x for x in coarse['FD_trajectories'] if x['direction']==2 and x['epsilon']==.001 and x['sign']==1)];cb=[budget(coarse,r) for r in coarse_rows];fb=[budget(fine,r) for r in fine['trajectories']];names=['work','source','heat','transport','remaining','residual']
 def delta(pair,index):return {n:pair[1][index][n]-pair[0][index][n] for n in names}
 rows=[]
 for i in range(22):
  check(cb[0][i]['time']==fb[0][2*i+1]['time'],'matched physical time');c=delta(cb,i);f=delta(fb,2*i+1);gap={n:f[n]-c[n] for n in names};components=dict(shear=gap['source'],heat=-gap['heat'],physical_reservoir=-gap['remaining'],net_transport=gap['transport'],budget_residual=-gap['residual']);identity=sum(components.values());check(abs(identity-gap['work'])<LD('.0001'),'signed physical-work discrepancy identity');rows.append(dict(time=cb[0][i]['time'],coarse_effect=c,fine_effect=f,effect_difference=gap,signed_components=components,identity_residual=identity-gap['work']))
 check(abs(rows[-1]['coarse_effect']['work']-LD(proof['coarse_physical_work_change_J']))<LD('.01') and abs(rows[-1]['fine_effect']['work']-LD(proof['half_timestep_physical_work_change_J']))<LD('.01'),'independent physical target reconstruction')
 first,last=rows[0],rows[-1];result.update(status='verified',matched_times=rows,first_interval_effect_gap_J=first['effect_difference']['work'],final_effect_gap_J=last['effect_difference']['work'],gap_after_first_interval_J=last['effect_difference']['work']-first['effect_difference']['work'],final_signed_components_J=last['signed_components'],maximum_differential_identity_residual_J=max(abs(r['identity_residual']) for r in rows),decision='Signed budget localizes algebraic contributors only. It does not identify initial-expenditure timing causally; use a matched-time trajectory intervention if the physical budget residual is small relative to the25J discrepancy.')
except Exception:result.update(status='failed',error=traceback.format_exc())
finally:
 result.update(producer=ref(__file__),specification=ref(SP),seconds=time.perf_counter()-START);OUT.write_text(json.dumps(plain(result),indent=2)+'\n')
print(json.dumps({k:plain(result.get(k)) for k in ['status','first_interval_effect_gap_J','final_effect_gap_J','final_signed_components_J','seconds','error']}))
if result['status']!='verified':raise SystemExit(1)
