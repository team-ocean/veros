"""Independent three-step circulation response and finite-bank audit."""
from pathlib import Path
import ast,copy,hashlib,json,time,traceback
import numpy as np
from scipy.optimize import brentq
from native_wbank_spectral_audit_v1 import spectral_reference
B=Path(__file__).resolve().parent
SP=B/'native-background-transport-three-step-saved-v1-specification.json';SPEC=json.loads(SP.read_text())
OUT=B/'native-background-transport-three-step-saved-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,physical_pairs=0,new_native_steps=0,AD_calls=0)
def ref(p):
 p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(okay,name):
 result['checks']+=1;assert bool(okay),name
def mixing_mid(b, settings, values=None):
    v = b if values is None else values
    r = (slice(2, 4), slice(2, 4))
    t = int(b['tau'])
    dt = LD(settings['dt_mom'])
    temp = v['temp'][r][:, :, :, t].astype(LD) - dt * v['dtemp_vmix'][r].astype(LD)
    salt = v['salt'][r][:, :, :, t].astype(LD) - dt * v['dsalt_vmix'][r].astype(LD)
    n = LD(settings['grav']) * (LD(0.000167) * np.diff(temp, axis=-1) - LD(0.00078) * np.diff(salt, axis=-1)) / b['dzw'][:-1].astype(LD)
    return (np.concatenate((n, n[..., -1:]), axis=-1) + v['Nsqr'][r][:, :, :, t].astype(LD)) / 2

def observer_tangent(a, b, d, normal, settings):
    r = (slice(2, 4), slice(2, 4))
    t0, t1 = (int(a['tau']), int(b['tau']))
    dt = LD(settings['dt_mom'])
    mid = mixing_mid(b, settings)
    dm = mixing_mid(b, settings, d)
    gamma = LD(settings['c_eps']) * np.sqrt(mid / 2)
    dgamma = gamma * dm / (2 * mid)
    mean = b['tke_diss'][r].astype(LD) / gamma
    dmean = (d['tke_diss'][r].astype(LD) - mean * dgamma) / gamma
    k = b['kappaM'][r].astype(LD)
    dk = d['kappaM'][r].astype(LD)
    width = b['dzw'].astype(LD).copy()
    width[-1] /= 2
    imported = np.zeros_like(mean)
    for i in range(3):
        flux = LD(settings['alpha_tke']) / (2 * LD(b['dzt'][i + 1])) * ((dk[..., i] + dk[..., i + 1]) * (mean[..., i + 1] - mean[..., i]) + (k[..., i] + k[..., i + 1]) * (dmean[..., i + 1] - dmean[..., i]))
        imported[..., i] += flux / width[i]
        imported[..., i + 1] -= flux / width[i + 1]
    e = normal['energy'].astype(LD)
    coef = normal['coefficient'].astype(LD)
    bank = LD(normal['background'])
    boundary = normal['boundary'].astype(LD)
    sl = (*r, slice(None), t1)
    feature = np.concatenate((d['temp'][sl].astype(LD).ravel(), d['salt'][sl].astype(LD).ravel(), (d['tke'][sl].astype(LD) / LD('1e-6')).ravel(), (d['kappaH'][r][..., :3].astype(LD) / coef[..., :3]).ravel(), d['u'][sl].astype(LD).ravel(), d['v'][sl].astype(LD).ravel(), (dt * d['K_diss_v'][r].astype(LD) / e).ravel(), (dt * d['P_diss_v'][r].astype(LD) / e).ravel(), (dt * d['tke_diss'][r].astype(LD) / e).ravel(), (dt * imported / e).ravel(), (d['research_background_energy'][r].astype(LD) / bank).ravel(), (d['research_background_kappa'][r][..., :3].astype(LD) / LD('2e-5')).ravel(), (dt * d['research_background_work'][r].astype(LD) / bank).ravel(), d['research_background_factor'][r].astype(LD).ravel(), (d['research_boundary_pe_flux'][r].astype(LD) / boundary).ravel()))
    rho = LD(settings['rho_0'])
    wv = a['area_t'][r][..., None].astype(LD) * width
    volume = a['area_t'][r][..., None].astype(LD) * a['dzt'].astype(LD)
    pe = rho * LD(settings['grav']) * np.sum((-LD(0.000167) * d['temp'][sl].astype(LD) + LD(0.00078) * d['salt'][sl].astype(LD)) * volume * a['zt'].astype(LD))
    physical = rho * dt * np.sum((dk[..., :3] * mid[..., :3] + k[..., :3] * dm[..., :3]) * wv[..., :3])
    allocation = np.array([pe, rho * dt * np.sum(d['K_diss_v'][r].astype(LD) * wv), rho * dt * np.sum(d['tke_diss'][r].astype(LD) * wv), rho * np.sum(d['tke'][sl].astype(LD) * wv), rho * dt * np.sum(imported[..., 1] * wv[..., 1]), physical, rho * dt * np.sum(d['research_background_work'][r].astype(LD) * wv), rho * np.sum(d['research_background_energy'][r].astype(LD) * wv)], dtype=LD)
    return (feature, allocation)

def physical_work(a, b, settings):
    t0, t1 = (int(a['tau']), int(b['tau']))
    mid = mixing_mid(b, settings)[..., :3]
    return LD(settings['rho_0']) * LD(settings['dt_mom']) * np.sum(b['kappaM'][2:4, 2:4, :3].astype(LD) * mid * a['area_t'][2:4, 2:4, None].astype(LD) * a['dzw'][:3].astype(LD))

def features(a, b, normalization, settings):
    t0, t1 = (int(a['tau']), int(b['tau']))
    r = (slice(2, 4), slice(2, 4))
    sl = (*r, slice(None), t1)
    energy, coefficient = (normalization['energy'].astype(LD), normalization['coefficient'].astype(LD))
    bank_ref = LD(normalization['background'])
    boundary = normalization['boundary'].astype(LD)
    nmid = mixing_mid(b, settings)
    gamma = LD(settings['c_eps']) * np.sqrt(nmid / 2)
    mean = b['tke_diss'][r].astype(LD) / gamma
    k = b['kappaM'][r].astype(LD)
    h = b['dzt'].astype(LD)
    width = b['dzw'].astype(LD).copy()
    width[-1] /= 2
    imported = np.zeros_like(mean)
    for i in range(3):
        flux = LD(settings['alpha_tke']) * 0.5 * (k[..., i] + k[..., i + 1]) * (mean[..., i + 1] - mean[..., i]) / h[i + 1]
        imported[..., i] += flux / width[i]
        imported[..., i + 1] -= flux / width[i + 1]
    dt = LD(settings['dt_tracer'])
    return np.concatenate((b['temp'][sl].astype(LD).ravel(), (b['salt'][sl].astype(LD) - 35).ravel(), (b['tke'][sl].astype(LD) / LD('1e-6')).ravel(), (b['kappaH'][r][..., :-1].astype(LD) / coefficient[..., :-1]).ravel(), b['u'][sl].astype(LD).ravel(), b['v'][sl].astype(LD).ravel(), (dt * b['K_diss_v'][r].astype(LD) / energy).ravel(), (dt * b['P_diss_v'][r].astype(LD) / energy).ravel(), (dt * b['tke_diss'][r].astype(LD) / energy).ravel(), (dt * imported / energy).ravel(), (b['research_background_energy'][r].astype(LD) / bank_ref).ravel(), (b['research_background_kappa'][r][..., :-1].astype(LD) / LD('2e-5')).ravel(), (dt * b['research_background_work'][r].astype(LD) / bank_ref).ravel(), b['research_background_factor'][r].astype(LD).ravel(), (b['research_boundary_pe_flux'][r].astype(LD) / boundary).ravel()))

def run():
 checked(SPEC['producer']);raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer'])
 check(raw['status']=='measured' and raw['native_evaluations']==19 and raw['AD_calls']==4 and len(raw['FD'])==4,'completed frozen three-step batch')
 check(all(c['passed'] for c in raw['checks']),'native prerequisites')
 check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean native resource record')
 check(json.loads(checked(primary['successive_verification']).read_text())['stage_composition_admitted'],'successive physical prerequisite')
 for name in ('policy','primitive','simulation_helper','carry_helper','observer_helper'):checked(primary[name])
 normal=read(raw['normalization']);settings=raw['settings'];rho=LD(settings['rho_0']);g=LD(settings['grav']);dt=LD(settings['dt_mom']);eps=LD(np.finfo(float).eps);r=(slice(2,4),slice(2,4))
 initial=read(raw['initial']);unperturbed=read(primary['unperturbed_initial']);floating={n for n,v in initial.items() if np.issubdtype(v.dtype,np.floating)}
 mode={n:initial[n].astype(LD)-unperturbed[n].astype(LD) for n in ('u','w')}
 width=initial['dzw'].astype(LD).copy();width[-1]/=2;wv=initial['area_t'][r][...,None].astype(LD)*width;volume=initial['area_t'][r][...,None].astype(LD)*initial['dzt'].astype(LD)
 initial_energy=rho*np.sum(initial['tke'][r][:,:,:,int(initial['tau'])].astype(LD)*wv)
 def control(a,z):
  check(a.keys()==initial.keys() and all(np.array_equal(a[n],initial[n]) for n in a if n not in ('u','w')),'only initial circulation varies')
  for n in mode:check(np.allclose(a[n],initial[n].astype(LD)+(LD(str(z[0]))-1)*mode[n],rtol=0,atol=500*eps*max(1,np.max(abs(initial[n])))),'analytic complete circulation histories')
 def pe_tangent(d,t):
  return rho*g*np.sum((-LD(1.67e-4)*d['temp'][r][:,:,:,t].astype(LD)+LD(.78e-3)*d['salt'][r][:,:,:,t].astype(LD))*volume*initial['zt'].astype(LD))
 # The outer verifier owns trajectory continuity; the frozen stage oracle owns each actual pair.
 stage=checked(SPEC['stage_audit']);text=stage.read_text()
 text=text.replace("checked(raw['producer'])", "checked(raw['producer']);raw=dict(raw,initial=PAIR['initial'],endpoint=PAIR['endpoint'])",1)
 text=text.replace("raw['native_evaluations']==1", "raw['native_evaluations']==19",1)
 line="    previous=read(prior['endpoint']);check(a.keys()==previous.keys() and all(np.array_equal(a[n],previous[n]) for n in a),'exact complete independently verified endpoint resumed')\n"
 check(text.count(line)==1,'one declared per-pair oracle adaptation');text=text.replace(line,'')
 text=text.replace('declared V12predictor-stage change','declared V13periodic-bank change').replace('all other V11physical and derivative equations preserved','all other V12physical and derivative equations preserved')
 nodes=[n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)];stage_spec=json.loads(checked(SPEC['stage_specification']).read_text());stage_spec.update(parent=SPEC['parent'],parent_guard=SPEC['parent_guard'])
 physical=[]
 def audit_pair(pair,step):
  a,b=read(pair['initial']),read(pair['endpoint']);scope=dict(Path=Path,ast=ast,copy=copy,hashlib=hashlib,json=json,np=np,LD=LD,brentq=brentq,spectral_reference=spectral_reference,SPEC=stage_spec,PAIR=pair,result=dict(checks=0,columns=[]))
  exec(compile(ast.Module(body=nodes,type_ignores=[]),str(stage),'exec'),scope);scope['run']();q=scope['result']
  check(q['status']=='verified' and q['stage_composition_admitted'] and all(q['gates'].values()),'original physical stage criteria');result['checks']+=q['checks'];result['physical_pairs']+=1
  t0,t1=int(a['tau']),int(b['tau']);check(t1==int(a['taup1']) and int(b['taum1'])==t0 and float(b['time']-a['time'])==dt and int(b['itt'])==int(a['itt'])+1 and int(b['carry_failure_code'])==0,'clocks/status/history rotation')
  for n in ('temp','salt','u','v','tke','Nsqr'):check(np.array_equal(a[n][...,t0],b[n][...,t0]),'incoming history preserved')
  factor=b['research_background_factor'][r];fund=b['research_background_energy'][r]
  if step<2:check(np.all(factor==1) and np.all(fund[...,:3]>0),'first two ample background stages')
  else:check(np.all((factor>0)&(factor<1)) and np.all(fund[...,2]<=500*eps*a['research_background_energy'][r][...,2]) and np.all(fund[...,:2]>0),'unique limiting third background stage')
  check(np.array_equal(b['research_background_energy'][-2:],b['research_background_energy'][2:4]) and np.array_equal(b['research_background_energy'][:2],b['research_background_energy'][-4:-2]),'periodic bank carry')
  temp=b['temp'][r][:,:,:,t1].astype(LD);salt=b['salt'][r][:,:,:,t1].astype(LD);density=rho*(-LD(1.67e-4)*(temp-LD(9.85))+LD(.78e-3)*(salt-35))
  check(np.allclose(b['rho'][r][:,:,:,t1],density,rtol=1e-12,atol=1e-13),'independent endpoint density')
  ns=g*(LD(1.67e-4)*np.diff(temp,axis=-1)-LD(.78e-3)*np.diff(salt,axis=-1))/a['dzw'][:-1].astype(LD)
  check(np.all(ns>0) and np.allclose(b['Nsqr'][r][:,:,:,t1],np.concatenate((ns,ns[...,-1:]),axis=-1),rtol=1e-11,atol=1e-14),'independent stable endpoint stratification')
  check(np.all(b['kappaM'][r]>=0) and np.max(b['kappaM'][r])<settings['kappaM_max'] and np.allclose(b['kappaH'][r],b['kappaM'][r]+b['research_background_kappa'][r],rtol=1e-12,atol=0),'separate nonnegative uncapped coefficients')
  f=features(a,b,normal,settings);e=q['energy_J'];imported=f[140:156].reshape(2,2,4)*normal['energy'].astype(LD)
  pe=rho*g*np.sum((-LD(1.67e-4)*(temp-a['temp'][r][:,:,:,t0].astype(LD))+LD(.78e-3)*(salt-a['salt'][r][:,:,:,t0].astype(LD)))*volume*initial['zt'].astype(LD))
  alloc=np.array([pe,e['source_pre'],e['heat'],rho*np.sum(b['tke'][r][:,:,:,t1].astype(LD)*wv),rho*np.sum(imported[...,1]*wv[...,1]),physical_work(a,b,settings),rho*dt*np.sum(b['research_background_work'][r].astype(LD)*wv),rho*np.sum(fund.astype(LD)*wv)],dtype=LD)
  physical.append(dict(label=pair['label'],step=step+1,gates=q['gates'],maximum_root_residual=max(c['actual_root_residual'] for c in q['columns']),maximum_physical_bank_relative_error=max(c['original_physical_bank_relative_error'] for c in q['columns']),global_energy_after_resolved_work_J=q['global_energy_including_surface_after_resolved_work_J'],original_global_bound_J=q['global_energy_recovery_bound_J'],free_surface_equation_error_m_s=q['free_surface_equation_error_m_s'],active_background_interface=2 if step==2 else None))
  return f,alloc
 def cumulative(alloc):
  value=np.sum(alloc,axis=0);value[3]=alloc[-1][3];value[7]=alloc[-1][7];return value
 def trajectory(row,label):
  control(read(row['initial']),row['controls']);previous=row['initial'];observations=[];allocations=[]
  check(len(row['states'])==len(row['step_features'])==3,'three actual steps')
  for step,state in enumerate(row['states']):
   f,alloc=audit_pair(dict(initial=previous,endpoint=state,label=label),step)
   check(np.allclose(f,read(row['step_features'][step])['features'],rtol=1e-12,atol=1e-11),'independent208actual observations')
   recorded=row['step_work_J'][step];check(abs(alloc[5]-recorded)<=500*eps*abs(alloc[5]),'independent physical mixing work')
   observations.append(f);allocations.append(alloc);previous=state
  return observations,allocations,cumulative(allocations)
 nominal=dict(raw['baseline'],controls=[1.],step_work_J=raw['baseline']['step_work']);base_features,base_allocations,base_cumulative=trajectory(nominal,'baseline')
 # Verify the declared physical equivalence against every historical point, without claiming ghost equality.
 for actual_item,old_item in zip(raw['baseline']['states'],primary['historical_states'],strict=True):
  actual,old=read(actual_item),read(old_item);check(actual.keys()==old.keys() and all(np.array_equal(v[2:4,2:4],old[n][2:4,2:4]) if v.ndim>=2 and v.shape[:2]==(6,6) else np.array_equal(v,old[n]) for n,v in actual.items()),'historical physical interiors bitwise preserved')
 product=raw['products'][0];initial_d=read(product['initial_tangent']);check(initial_d.keys()==floating and all(np.array_equal(v,mode[n] if n in mode else np.zeros_like(v)) for n,v in initial_d.items()),'analytic complete initial circulation tangent')
 tangents=[];allocations=[];errors=[];previous=initial
 for step,item in enumerate(product['steps']):
  b=read(raw['baseline']['states'][step]);d=read(item['carry_tangent']);check(d.keys()==floating and all(np.isfinite(v).all() and v.shape==initial[n].shape for n,v in d.items()),'complete finite carried tangent')
  f,alloc=observer_tangent(previous,b,d,normal,settings);alloc[0]-=pe_tangent(d,int(previous['tau']));native=read(item['features'])
  check(np.allclose(f,native['tangent'],rtol=1e-11,atol=1e-9) and np.allclose(native['primal'],base_features[step],rtol=1e-12,atol=1e-11),'independent analytic208observation tangent')
  check(np.isclose(alloc[5],item['work_tangent'],rtol=1e-11,atol=1e-9),'independent physical mixing-work tangent')
  t0,t1=int(previous['tau']),int(b['tau']);di=rho*np.sum(d['tke'][r][:,:,:,t0].astype(LD)*wv);closure=di+alloc[1]-alloc[2]-alloc[3]-alloc[5]
  scale=rho*np.sum((abs(d['tke'][r][:,:,:,t0].astype(LD))+abs(d['tke'][r][:,:,:,t1].astype(LD))+dt*(abs(d['K_diss_v'][r].astype(LD))+abs(d['tke_diss'][r].astype(LD))+abs(d['P_diss_v'][r].astype(LD))))*wv)
  check(abs(closure)<=500*eps*(scale+1),'directional physical energy closure')
  tangents.append(f);allocations.append(alloc);errors.append(float(np.max(abs(f-native['tangent']))));previous=b
 total_derivative=cumulative(allocations);check(np.isclose(total_derivative[5],product['cumulative_work_tangent_J'],rtol=1e-11,atol=1e-9),'independent cumulative mixing-work derivative')
 reverse=raw['reverse'];carry=read(reverse['carry_gradient']);seeded=read(reverse['products']);seed=np.cos(np.arange(208)+.5);seed/=np.linalg.norm(seed)
 check(carry.keys()==floating and all(np.isfinite(v).all() and v.shape==initial[n].shape for n,v in carry.items()),'complete finite initial cotangent')
 check(np.array_equal(seed,seeded['seed']),'frozen terminal observation seed');gradient=sum(np.sum(carry[n].astype(LD)*mode[n]) for n in mode);target=np.dot(tangents[-1],seed.astype(LD));transpose=abs(gradient-target)
 check(np.allclose([gradient],seeded['gradient'],rtol=primary['criteria']['transpose_rtol'],atol=primary['criteria']['transpose_atol']) and np.isclose(gradient,target,rtol=primary['criteria']['transpose_rtol'],atol=primary['criteria']['transpose_atol']),'independent three-step complete reverse contraction')
 replay,last=read(reverse['endpoint']),read(raw['baseline']['states'][-1]);check(replay.keys()==last.keys() and all(np.array_equal(replay[n],last[n]) for n in last),'exact150field checkpoint final replay')
 stats=reverse['statistics'];check(stats['forward_steps']==3 and stats['reverse_steps']==3 and stats['recomputed_steps']==4 and stats['peak_ram_checkpoints']==2 and stats['reverse_compiler_options']==primary['reverse']['compiler_options'],'frozen three-step checkpoint schedule')
 cases={};trials=[];entries=[];cumulative_entries=[]
 for row in raw['FD']:
  fs,alloc,total=trajectory(row,'FD-'+str(row['epsilon'])+'-'+str(row['sign']));cases[(row['epsilon'],row['sign'])]=(fs,alloc,total)
  change=total[5]-base_cumulative[5];pred=LD(row['sign'])*LD(str(row['epsilon']))*total_derivative[5]
  trials.append(dict(epsilon=row['epsilon'],sign=row['sign'],cumulative_physical_work_change_J=float(change),predicted_change_J=float(pred),remainder_J=float(abs(change-pred)),prediction_error_fraction=float(abs(change-pred)/abs(pred))))
 for epsilon in primary['FD_scales']:
  plus,minus=cases[(epsilon,1)],cases[(epsilon,-1)]
  for step in range(3):
   fd=(plus[0][step]-minus[0][step])/(2*LD(str(epsilon)));afd=(plus[1][step]-minus[1][step])/(2*LD(str(epsilon))*initial_energy)
   error=[float(np.linalg.norm(fd[lo:hi]-tangents[step][lo:hi])) for _,lo,hi in primary['feature_groups']];bound=[primary['criteria']['FD_absolute']+primary['criteria']['FD_relative']*float(np.linalg.norm(tangents[step][lo:hi])) for _,lo,hi in primary['feature_groups']]
   passed=[e<=v for e,v in zip(error,bound)];ae=abs(afd-allocations[step]/initial_energy);ab=primary['criteria']['FD_absolute']+primary['criteria']['FD_relative']*abs(allocations[step]/initial_energy)
   check(all(passed) and np.all(ae<=ab),'original stepwise groupedFD/allocation criteria')
   entries.append(dict(epsilon=epsilon,step=step+1,feature_group_pass=passed,feature_error_to_tolerance=[e/v for e,v in zip(error,bound)],allocation_pass=(ae<=ab).tolist()))
  fd=(plus[2]-minus[2])/(2*LD(str(epsilon))*initial_energy);error=abs(fd-total_derivative/initial_energy);bound=primary['criteria']['FD_absolute']+primary['criteria']['FD_relative']*abs(total_derivative/initial_energy)
  check(np.all(error<=bound),'original cumulative allocation FDcriteria');cumulative_entries.append(dict(epsilon=epsilon,passes=(error<=bound).tolist()))
 orders=[]
 for sign in (-1,1):
  pair=[next(t for t in trials if t['sign']==sign and t['epsilon']==e) for e in (.001,.0003)];order=float(np.log(LD(pair[1]['remainder_J'])/LD(pair[0]['remainder_J']))/np.log(LD('.0003')/LD('.001')))
  orders.append(dict(sign=sign,order=order,passed=order>=primary['finite_criteria']['minimum_Taylor_order']))
 admitted=all(t['passed'] for t in orders) and all(t['prediction_error_fraction']<=primary['finite_criteria']['maximum_prediction_error_fraction'] for t in trials if t['sign']==1 and t['epsilon']==.001)
 check(result['physical_pairs']==15,'all15ordinary physical pairs')
 result.update(status='verified',three_step_circulation_admitted=admitted,physical=physical,feature_group_checks=90,step_allocation_checks=48,cumulative_allocation_checks=16,FD=entries,cumulative_FD=cumulative_entries,Taylor_orders=orders,Taylor_trials=trials,cumulative_physical_work_derivative_J=float(total_derivative[5]),maximum_transpose_error=float(transpose),maximum_analytic_observer_error=max(errors),checkpoint_final150fields_exact=True,decision='Three-step circulation response through limiting background funds passes original physical/derivative/finite gates.' if admitted else 'Physical and derivative evidence retained; original cumulative finite-response gate remains failed.',scope='Coherent V13three fine steps through2.63671875s, normalized circulation strength. Actual native free-surface and unique limiting third-step Wbank. Final150field replay verified; no longer-time, matched-time, funding-control, source-model, nonlinear or global adoption.',original_native_funding_Taylor_gate_cleared=False)
try:
 run()
except Exception:
 result.update(status='failed',error=traceback.format_exc())
finally:
 result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START);OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','three_step_circulation_admitted','physical_pairs','feature_group_checks','maximum_transpose_error','Taylor_orders','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
