"""Independent resolved-circulation physical, observer and sensitivity audit."""
from pathlib import Path
import ast,copy,hashlib,json,time,traceback
import numpy as np
from scipy.optimize import brentq
from native_wbank_spectral_audit_v1 import spectral_reference
B=Path(__file__).resolve().parent
SP=B/'native-background-transport-products-saved-v1-specification.json';SPEC=json.loads(SP.read_text())
OUT=B/'native-background-transport-products-saved-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,physical_pairs=0,new_native_steps=0,AD_calls=0)
def ref(p):
 p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(okay,name):
 result['checks']+=1;assert bool(okay),name
def mixing_mid(b,settings,values=None):
 v=b if values is None else values;r=(slice(2,4),slice(2,4));t=int(b['tau']);dt=LD(settings['dt_mom'])
 temp=v['temp'][r][:,:,:,t].astype(LD)-dt*v['dtemp_vmix'][r].astype(LD)
 salt=v['salt'][r][:,:,:,t].astype(LD)-dt*v['dsalt_vmix'][r].astype(LD)
 n=LD(settings['grav'])*(LD(1.67e-4)*np.diff(temp,axis=-1)-LD(.78e-3)*np.diff(salt,axis=-1))/b['dzw'][:-1].astype(LD)
 return (np.concatenate((n,n[...,-1:]),axis=-1)+v['Nsqr'][r][:,:,:,t].astype(LD))/2

def observer_tangent(a, b, d, normal, settings):
    r = (slice(2, 4), slice(2, 4))
    t0, t1 = (int(a['tau']), int(b['tau']))
    dt = LD(settings['dt_mom'])
    mid = mixing_mid(b,settings)
    dm = mixing_mid(b,settings,d)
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
    mid = mixing_mid(b,settings)[...,:3]
    return LD(settings['rho_0']) * LD(settings['dt_mom']) * np.sum(b['kappaM'][2:4, 2:4, :3].astype(LD) * mid * a['area_t'][2:4, 2:4, None].astype(LD) * a['dzw'][:3].astype(LD))
def features(a, b, normalization, settings):
    t0, t1 = (int(a['tau']), int(b['tau']))
    r = (slice(2, 4), slice(2, 4))
    sl = (*r, slice(None), t1)
    energy, coefficient = (normalization['energy'].astype(LD), normalization['coefficient'].astype(LD))
    bank_ref = LD(normalization['background'])
    boundary = normalization['boundary'].astype(LD)
    nmid = mixing_mid(b,settings)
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
 retained=json.loads(checked(primary['retained_products']).read_text());check(raw['status']=='measured' and raw['native_evaluations']==1 and raw['AD_calls']==1 and len(raw['FD'])==4,'completed corrected observer/reverse batch')
 check(retained['status']=='measured' and retained['native_evaluations']==6 and retained['AD_calls']==2,'retained native forward and ordinary rays')
 for report in (raw,retained):check(all(v['passed'] for v in report['checks']),'native prerequisites')
 check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean corrected reverse guard')
 a,b=read(raw['initial']),read(raw['baseline_endpoint']);unperturbed=read(primary['unperturbed_initial']);normal=read(raw['normalization']);settings=raw['settings'];t0,t1=int(a['tau']),int(b['tau']);dt=LD(settings['dt_mom']);rho=LD(settings['rho_0']);eps=LD(np.finfo(float).eps)
 floating={n for n,v in a.items() if np.issubdtype(v.dtype,np.floating)};mode={n:a[n].astype(LD)-unperturbed[n].astype(LD) for n in ('u','w')}
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(raw['provenance'][name]==retained['provenance'][name],'runtime '+name)
 def control(actual,z):
  check(actual.keys()==a.keys() and all(np.array_equal(actual[n],a[n]) for n in a if n not in ('u','w')),'only circulation U/Wcontrol varies')
  for n in ('u','w'):check(np.allclose(actual[n],a[n].astype(LD)+(LD(str(z[0]))-1)*mode[n],rtol=0,atol=500*eps*max(1,np.max(abs(a[n])))),'analytic complete circulation histories/halos')
 # Reuse independent stage decomposition for each actual ordinary pair.
 stage=checked(SPEC['stage_audit']);text=stage.read_text();text=text.replace("checked(raw['producer'])", "checked(raw['producer']);raw=dict(raw,initial=PAIR['initial'],endpoint=PAIR['endpoint']);primary=dict(primary,circulation_amplitude_m_s=.1*PAIR['controls'][0])",1)
 text=text.replace("raw['native_evaluations']==1", "raw['native_evaluations']==6",1)
 text=text.replace("    q=np.stack", "    q=np.stack")
 nodes=[n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)]
 stage_spec=json.loads(checked(SPEC['stage_specification']).read_text());stage_spec.update(parent=primary['retained_products'],parent_guard=SPEC['retained_guard'])
 physical=[]
 def audit(pair):
  aa,bb=read(pair['initial']),read(pair['endpoint']);control(aa,pair['controls'])
  scope=dict(Path=Path,ast=ast,copy=copy,hashlib=hashlib,json=json,np=np,LD=LD,brentq=brentq,spectral_reference=spectral_reference,SPEC=stage_spec,PAIR=pair,result=dict(checks=0,columns=[]))
  exec(compile(ast.Module(body=nodes,type_ignores=[]),str(stage),'exec'),scope);scope['run']();r=scope['result'];check(r['status']=='verified' and r['stage_composition_admitted'] and all(r['gates'].values()),'all original stage physical gates')
  result['checks']+=r['checks'];result['physical_pairs']+=1;physical.append(dict(controls=pair['controls'],gates=r['gates'],maximum_root_residual=max(c['actual_root_residual'] for c in r['columns']),maximum_physical_bank_relative_error=max(c['original_physical_bank_relative_error'] for c in r['columns']),global_residual_J=r['global_energy_after_resolved_work_J'],global_bound_J=r['global_energy_recovery_bound_J']))
  check(int(bb['tau'])==int(aa['taup1']) and int(bb['taum1'])==int(aa['tau']) and float(bb['time']-aa['time'])==dt and int(bb['itt'])==int(aa['itt'])+1 and int(bb['carry_failure_code'])==0,'clocks/status/history rotation')
  for n in ('temp','salt','u','v','Nsqr','tke'):check(np.array_equal(aa[n][...,int(aa['tau'])],bb[n][...,int(aa['tau'])]),'incoming history preserved')
  rr=(slice(2,4),slice(2,4));tt=int(bb['tau']);temp=bb['temp'][rr][:,:,:,tt].astype(LD);salt=bb['salt'][rr][:,:,:,tt].astype(LD)
  density=rho*(-LD(1.67e-4)*(temp-LD(9.85))+LD(.78e-3)*(salt-35))
  check(np.allclose(bb['rho'][rr][:,:,:,tt],density,rtol=1e-12,atol=1e-13),'independent endpoint linear density')
  n=LD(settings['grav'])*(LD(1.67e-4)*np.diff(temp,axis=-1)-LD(.78e-3)*np.diff(salt,axis=-1))/aa['dzw'][:-1].astype(LD)
  check(np.all(n>0) and np.allclose(bb['Nsqr'][rr][:,:,:,tt],np.concatenate((n,n[...,-1:]),axis=-1),rtol=1e-11,atol=1e-14),'stable independent endpoint stratification')
  check(np.all(bb['kappaM'][rr]>=0) and np.max(bb['kappaM'][rr])<settings['kappaM_max'] and np.allclose(bb['kappaH'][rr],bb['kappaM'][rr]+bb['research_background_kappa'][rr],rtol=1e-12,atol=0),'separate nonnegative diffusivities and inactive viscosity bound')
  check(np.all(bb['research_background_factor'][rr]==1) and np.all(bb['research_background_energy'][rr][...,:3]>0),'ample finite background branch remains funded')
  observed=features(aa,bb,normal,settings);energy=r['energy_J'];width=aa['dzw'].astype(LD).copy();width[-1]/=2;wv=aa['area_t'][rr][...,None].astype(LD)*width
  imported=observed[140:156].reshape(2,2,4)*normal['energy'].astype(LD)
  pe=LD(settings['grav'])*rho*np.sum((-LD(1.67e-4)*(temp-aa['temp'][rr][:,:,:,int(aa['tau'])].astype(LD))+LD(.78e-3)*(salt-aa['salt'][rr][:,:,:,int(aa['tau'])].astype(LD)))*aa['area_t'][rr][...,None].astype(LD)*aa['dzt'].astype(LD)*aa['zt'].astype(LD))
  alloc=np.array([pe,energy['source_pre'],energy['heat'],rho*np.sum(bb['tke'][rr][:,:,:,tt].astype(LD)*wv),rho*np.sum(imported[...,1]*wv[...,1]),physical_work(aa,bb,settings),energy['work_true']-float(physical_work(aa,bb,settings)),rho*np.sum(bb['research_background_energy'][rr].astype(LD)*wv)],dtype=LD)
  # Background allocation uses its own saved diagnostic, avoiding total-minus-physical cancellation.
  alloc[6]=rho*dt*np.sum(bb['research_background_work'][rr].astype(LD)*wv)
  return observed,alloc
 control(a,[1.]);baseline,baseline_alloc=audit(dict(initial=raw['initial'],endpoint=raw['baseline_endpoint'],controls=[1.]))
 check(np.allclose(baseline,read(raw['baseline_features'])['features'],rtol=1e-12,atol=1e-11),'independent complete208baseline observations')
 item=raw['products'][0];initial=read(item['initial_tangent']);d=read(item['carry_tangent'])
 check(initial.keys()==floating and all(np.array_equal(v,mode[n] if n in mode else np.zeros_like(v)) for n,v in initial.items()),'analytic full initial circulation tangent')
 check(d.keys()==floating and all(np.isfinite(v).all() and v.shape==a[n].shape for n,v in d.items()),'complete finite carried tangent')
 analytic,allocation=observer_tangent(a,b,d,normal,settings);native=read(item['features']);check(np.allclose(native['primal'],baseline,rtol=1e-12,atol=1e-11),'corrected observer primal')
 check(np.allclose(analytic,native['tangent'],rtol=1e-11,atol=1e-9),'independent analytic complete208observer tangent')
 width=a['dzw'].astype(LD).copy();width[-1]/=2;wv=a['area_t'][2:4,2:4,None].astype(LD)*width;initial_energy=rho*np.sum(a['tke'][2:4,2:4,:,t0].astype(LD)*wv)
 closure=allocation[1]-allocation[2]-allocation[3]-allocation[5]
 scale=rho*np.sum((abs(d['tke'][2:4,2:4,:,t1].astype(LD))+dt*(abs(d['K_diss_v'][2:4,2:4].astype(LD))+abs(d['tke_diss'][2:4,2:4].astype(LD))+abs(d['P_diss_v'][2:4,2:4].astype(LD))))*wv)
 check(abs(closure)<=500*eps*(scale+1),'directional physical energy allocation')
 reverse=raw['reverse'];carry=read(reverse['carry_gradient']);seeded=read(reverse['products']);seed=np.cos(np.arange(208)+.5);seed/=np.linalg.norm(seed)
 check(carry.keys()==floating and all(np.isfinite(v).all() and v.shape==a[n].shape for n,v in carry.items()),'complete finite input cotangent')
 check(np.array_equal(seed,seeded['seed']),'fixed208feature cotangent');gradient=sum(np.sum(carry[n].astype(LD)*mode[n]) for n in mode)
 check(np.allclose([gradient],seeded['gradient'],rtol=primary['criteria']['transpose_rtol'],atol=primary['criteria']['transpose_atol']),'analytic complete circulation pullback')
 transpose=abs(gradient-np.dot(analytic,seed.astype(LD)));check(np.isclose(gradient,np.dot(analytic,seed.astype(LD)),rtol=primary['criteria']['transpose_rtol'],atol=primary['criteria']['transpose_atol']),'independent full carry forward/reverse agreement')
 replay=read(reverse['endpoint']);check(replay.keys()==b.keys() and all(np.array_equal(replay[n],b[n]) for n in b),'exact150field checkpoint replay')
 stats=reverse['statistics'];check(stats['forward_steps']==stats['recomputed_steps']==stats['reverse_steps']==stats['peak_ram_checkpoints']==1 and stats['reverse_compiler_options']==primary['reverse']['compiler_options'],'frozen checkpoint policy')
 cases={};trials=[];entries=[]
 for row in raw['FD']:
  f,alloc=audit(row);check(np.allclose(f,read(row['features'])['features'],rtol=1e-12,atol=1e-11),'independent corrected actual-change observations')
  cases[(row['epsilon'],row['sign'])]=(f,alloc);change=alloc[5]-baseline_alloc[5];pred=LD(row['sign'])*LD(str(row['epsilon']))*allocation[5]
  trials.append(dict(epsilon=row['epsilon'],sign=row['sign'],physical_work_change_J=float(change),predicted_change_J=float(pred),remainder_J=float(abs(change-pred)),prediction_error_fraction=float(abs(change-pred)/abs(pred))))
 for epsilon in primary['FD_scales']:
  plus,minus=cases[(epsilon,1)],cases[(epsilon,-1)];fd=(plus[0]-minus[0])/(2*LD(str(epsilon)));afd=(plus[1]-minus[1])/(2*LD(str(epsilon))*initial_energy)
  errors=[float(np.linalg.norm(fd[lo:hi]-analytic[lo:hi])) for _,lo,hi in primary['feature_groups']]
  bounds=[primary['criteria']['FD_absolute']+primary['criteria']['FD_relative']*float(np.linalg.norm(analytic[lo:hi])) for _,lo,hi in primary['feature_groups']]
  passes=[e<=v for e,v in zip(errors,bounds)];ae=abs(afd-allocation/initial_energy);ab=primary['criteria']['FD_absolute']+primary['criteria']['FD_relative']*abs(allocation/initial_energy)
  check(all(passes) and np.all(ae<=ab),'original groupedFD and allocation criteria')
  entries.append(dict(epsilon=epsilon,feature_group_pass=passes,feature_group_error_to_tolerance=[e/v for e,v in zip(errors,bounds)],allocation_pass=(ae<=ab).tolist()))
 orders=[]
 for sign in (-1,1):
  pair=[next(t for t in trials if t['sign']==sign and t['epsilon']==e) for e in (.001,.0003)]
  order=float(np.log(LD(pair[1]['remainder_J'])/LD(pair[0]['remainder_J']))/np.log(LD('.0003')/LD('.001')))
  orders.append(dict(sign=sign,order=order,passed=order>=primary['finite_criteria']['minimum_Taylor_order']))
 finite_pass=all(o['passed'] for o in orders) and all(t['prediction_error_fraction']<=primary['finite_criteria']['maximum_prediction_error_fraction'] for t in trials if t['sign']==1 and t['epsilon']==.001)
 check(result['physical_pairs']==5,'all five ordinary circulation physical pairs')
 result.update(status='verified',transport_products_admitted=finite_pass,physical=physical,feature_group_checks=30,allocation_checks=16,FD=entries,Taylor_trials=trials,Taylor_orders=orders,maximum_transpose_error=float(transpose),maximum_analytic_observer_absolute_error=float(np.max(abs(analytic-native['tangent']))),physical_work_derivative_J=float(allocation[5]),directional_physical_energy_residual_J=float(closure),decision='One-step circulation response passes original physical/derivative/finite criteria.' if finite_pass else 'Physical and grouped derivative checks retained separately; finite physical-work gate fails.',scope='V12stable linear-EOS2x2x4tile; one0.87890625s step and normalized circulation strength at1. Corrected208observer import and complete carry reverse. No longer-time, nonlinear, source-model or global adoption.',original_ordinary_native_Taylor_gate_cleared=False)
try:
 run()
except Exception:
 result.update(status='failed',error=traceback.format_exc())
finally:
 result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START);OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','transport_products_admitted','physical_pairs','feature_group_checks','maximum_transpose_error','Taylor_orders','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
