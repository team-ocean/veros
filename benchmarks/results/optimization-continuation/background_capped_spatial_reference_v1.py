"""Coupled first-interval reference with actual capped viscosity and heat moments."""
from pathlib import Path
import ast,hashlib,json,time,traceback
import numpy as np
from capped_tke_coupled_moments_v1 import conditional
B=Path(__file__).resolve().parent;SP=B/'background-capped-spatial-reference-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'background-capped-spatial-reference-v1.json';assert not OUT.exists();START=time.perf_counter();L=np.longdouble
result=dict(status='running',checks=0,native_steps=0,AD_calls=0,local_roots=0,moment_solves=0,solutions=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(okay,name):result['checks']+=1;assert bool(okay),name

def moments(data,s,k,limits,method='DOP853'):
 result['moment_solves']+=1;assert result['moment_solves']<=SPEC['budget']['maximum_moment_solves'],'conditional moment solve cap';return conditional(data,s,k,cn,limits,method)

def physical(data,s,k,v,crit,limits):
 eps=L(np.finfo(float).eps);dt=L(s['dt_mom']);rho=L(s['rho_0']);g=L(s['grav']);wv=data['volume'].astype(L);old=data['energy'].astype(L);end=v['end'].astype(L);mean=v['mean'].astype(L);n=v['nmid'].astype(L);nx=data['nx'];work=dt*k.astype(L)*n;work[:,-1]=0;bgwork=dt*np.r_[np.full(3,2e-5),0.].astype(L)*n;heat=dt*v['heat'].astype(L);flow=(dt*v['transport'].astype(L)@mean.ravel()).reshape(nx,4)
 root=float(np.max(abs(k-v['target'])/np.maximum(k,v['target'])));check(root<=crit['root_absolute'],'original mean-viscosity constitutive root tolerance')
 check(np.all(end>=0) and v['min_energy']>=0 and np.all(mean>=0) and np.all(n>0) and np.all(k>=0) and np.max(k)<s['kappaM_max'],'strict nonnegative capped trajectory/coefficient and stable state')
 check(v['actual_length_ratio_max']<=1. and v['cap_active_initial_count']>0,'actual constitutive geometric cap enforced in new active regime')
 balance=old+dt*v['production'].astype(L)+flow-end-work-heat;scale=np.max(old+dt*v['production'].astype(L)+np.maximum(flow,0));bank=float(np.max(abs(balance))/scale);check(bank<=crit['bank_relative_eps']*eps,'original local energy/work/nonlinear-heat bank identity')
 final_bg=data['bank'].astype(L)-bgwork;check(np.all(final_bg>=0) and np.all(final_bg[:,:3]>0),'original ample finite background remains feasible')
 area=L(data['dx']*data['cross']);volume=area*data['h'].astype(L);z=CONSTANTS['zt'].astype(L);pe=rho*g*np.sum((-L(1.67e-4)*(v['temp'].astype(L)-data['pre']['temp'].astype(L))+L(.78e-3)*(v['salt'].astype(L)-data['pre']['salt'].astype(L)))*volume*z);boundary=-rho*g*L(1.67e-4)*z[-1]*dt*L(data['forcing']['temp'][0])*area*nx
 check(abs(pe-boundary-rho*np.sum((work+bgwork)*wv))<=L(crit['PE_recovery_bound_J']),'original CNmixing PEwork recovery')
 for name in ('temp','salt'):
  residual=np.sum((v[name].astype(L)-data['pre'][name].astype(L))*volume,axis=1)-dt*data['forcing'][name].astype(L)*area;inventory=np.maximum(1,abs(np.sum(data['pre'][name].astype(L)*volume,axis=1)));check(np.all(abs(residual)<=L(crit['inventory_relative'])*inventory),'original forced tracer inventory')
 kinetic=rho/2*np.sum((v['u'].astype(L)-data['u'].astype(L))*(v['u'].astype(L)+data['u'].astype(L))*volume);source=rho*dt*np.sum(v['production'].astype(L)*wv);face_credit=rho*dt*np.sum(v['stress'].astype(L)*wv);check(abs(face_credit-source)<=crit['bank_relative_eps']*eps*max(1,abs(face_credit)),'original face-to-energy-source conservative mapping')
 bound=L(0)
 for i in range(nx):
  ke0=rho/2*np.sum(data['u'][i].astype(L)**2*volume);ke1=rho/2*np.sum(v['u'][i].astype(L)**2*volume);pe0=rho*g*np.sum((-L(1.67e-4)*(data['temp'][i].astype(L)-L(9.85))+L(.78e-3)*(data['salt'][i].astype(L)-35))*volume*z);local_pe=rho*g*np.sum((-L(1.67e-4)*(v['temp'][i].astype(L)-data['pre']['temp'][i].astype(L))+L(.78e-3)*(v['salt'][i].astype(L)-data['pre']['salt'][i].astype(L)))*volume*z)
  terms=[ke0,ke1,pe0,pe0+local_pe,rho*np.sum(old[i]*wv[i]),rho*np.sum(end[i]*wv[i]),rho*dt*np.sum(v['production'][i].astype(L)*wv[i]),rho*np.sum(work[i]*wv[i]),rho*np.sum(heat[i]*wv[i]),rho*np.sum(data['bank'][i].astype(L)*wv[i]),rho*np.sum(final_bg[i]*wv[i]),rho*np.sum(bgwork[i]*wv[i]),boundary/nx];bound+=500*eps*(sum(abs(t) for t in terms)+1)
 global_balance=kinetic+pe-boundary+rho*np.sum((end-old-bgwork+heat)*wv);check(abs(global_balance)<=bound and abs(kinetic+source)<=bound,'original global friction/mixing/energy/background/heat recovery')
 return dict(root_residual=root,physical_bank_relative_error=bank,global_energy_residual_J=float(global_balance),original_global_bound_J=float(bound),mixing_work_J=float(rho*np.sum(work*wv)),cap_active_initial_count=v['cap_active_initial_count'],cap_active_sample_count=v['cap_active_sample_count'],initial_empty_energy_count=int(np.sum(old==0)),floor_active_initial_count=v['floor_active_initial_count'],maximum_free_length_cap_ratio=v['free_cap_ratio_max'],maximum_actual_length_cap_ratio=v['actual_length_ratio_max'],minimum_ODE_energy=v['min_energy'],maximum_viscosity=float(k.max()))

try:
 checked(SPEC['producer']);checked(SPEC['primitive']);checked(SPEC['native_TKE_source']);coarse=json.loads(checked(SPEC['coarse_reference']).read_text());check(coarse['status']=='verified' and coarse['capped_coupled_reference_exists'],'verified32cellcapped coupled prerequisite')
 coarse_spec=json.loads(checked(coarse['specification']).read_text());check(coarse_spec['primitive']==SPEC['primitive'],'same capped moment physics')
 cap=json.loads(checked(coarse_spec['cap_reference']).read_text());native=json.loads(checked(coarse_spec['parent']).read_text());spatial=json.loads(checked(coarse_spec['spatial_reference']).read_text());primary=json.loads(checked(spatial['specification']).read_text());s=native['settings'];crit=primary['physical_criteria'];a=read(native['cases'][0]['initial']);base=read(primary['unperturbed_initial']);CONSTANTS=dict(zt=a['zt']);limits=np.array(cap['geometric_length_limits_m'])
 for item,names in [(primary['cn_helper'],{'cn'}),(SPEC['spatial_helper'],{'stratification','fixture'})]:
  source=checked(item);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
 # Recompute the conditional coarse root/work once; coupled roots themselves are reused.
 check(list(json.loads(checked(SPEC['coarse_guard']).read_text()))==['resource_budget'],'clean32cellreference guard')
 first=coarse['solutions'][0];data=fixture(a,base,32,1.,s);k=np.array(first['viscosity']);v=moments(data,s,k,limits);summary=physical(data,s,k,v,crit,limits);check(abs(summary['mixing_work_J']-first['mixing_work_J'])<=.01,'coarse conditional work reproduced within frozen .01Jbudget')
 result['coarse_calibration']=summary
 for control in SPEC['controls']:
  data=fixture(a,base,SPEC['nx'],control,s);original=next(q for q in coarse['solutions'] if q['control']==control);kg=np.array(original['viscosity']);xp=(np.arange(32)-.5)*6250.;xc=(np.arange(SPEC['nx'])-.5)*200000/SPEC['nx'];k=np.stack([np.interp(xc,xp,kg[:,j],period=200000.) for j in range(4)],axis=1);result['local_roots']+=1
  for iteration in range(SPEC['budget']['maximum_fixed_point_iterations']):
   v=moments(data,s,k,limits);error=float(np.max(abs(k-v['target'])/np.maximum(k,v['target'])))
   if error<=SPEC['root_iteration_relative_tolerance']:break
   k=v['target']
  check(error<=SPEC['root_iteration_relative_tolerance'],'bounded64cellcapped coupled fixed point converged');summary=physical(data,s,k,v,crit,limits);independent=moments(data,s,k,limits,method='RK45')
  check(all(np.allclose(v[n],independent[n],rtol=1e-11,atol=1e-16) for n in ('end','mean','target','heat')),'independent nonlinear moments at original tolerances')
  check(np.max(abs(k-independent['target'])/np.maximum(k,independent['target']))<=crit['root_absolute'],'independent64cellnonlinear constitutive root')
  work_alt=L(s['rho_0'])*L(s['dt_mom'])*np.sum(independent['target'][:,:3].astype(L)*independent['nmid'][:,:3].astype(L)*data['volume'][:,:3].astype(L));work_error=float(abs(work_alt-L(summary['mixing_work_J'])));check(work_error<=SPEC['maximum_point_work_error_J'],'independent moment work meets frozen .01Jpointbudget')
  result['solutions'].append(dict(control=control,nx=SPEC['nx'],fixed_point_iterations=iteration+1,independent_work_J=float(work_alt),independent_work_error_J=work_error,independent_moment_maximum_absolute_difference=max(float(np.max(abs(v[n]-independent[n]))) for n in ('end','mean','target','heat')),viscosity=k.tolist(),**summary))
 check(result['local_roots']==2,'two new64cellcoupled roots');effect=result['solutions'][1]['mixing_work_J']-result['solutions'][0]['mixing_work_J'];alt_effect=result['solutions'][1]['independent_work_J']-result['solutions'][0]['independent_work_J'];check(abs(effect-alt_effect)<=SPEC['maximum_effect_work_error_J'],'independent useful effect meets frozen .02Jbudget');frozen=SPEC['frozen32cell_effect_J'];shift=effect-frozen;fraction=abs(shift)/abs(frozen);passed=bool(fraction<=SPEC['maximum_effect_relative_spatial_fraction'])
 result.update(status='verified',capped_spatial_screen_passed=passed,coarse32_effect_J=frozen,finer64_effect_J=effect,independent_finer_effect_J=alt_effect,spatial_response_shift_J=shift,spatial_shift_fraction_of_frozen_effect=fraction,maximum_effect_relative_spatial_fraction=SPEC['maximum_effect_relative_spatial_fraction'],original_inactive_geometric_cap_gate_cleared=False,decision='Capped32to64paired reference passes the frozen effect-relative spatial budget; only a separately specified native/differentiable moment test becomes actionable.' if passed else 'Capped reference retains discrete physical correctness but fails the paired spatial budget; park native expansion pending one identified spatial-error discriminator.',scope='Two new64cellcapped mean-moment roots plus reused32cellroots, same declared continuum field/domain/original first-interval+/-.001usefulcontrol(actualpoints1and1.001). Independent moment and effect accuracy checked. Paired screen,not continuum convergence; no native,derivative,time,longer,heat-feedback or adoption claim. Original inactive-cap and earlier coarse spatial failures retained.')
except Exception:result.update(status='failed',error=traceback.format_exc())
finally:
 result.update(producer=ref(__file__),specification=ref(SP),seconds=time.perf_counter()-START);OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','local_roots','moment_solves','capped_spatial_screen_passed','finer64_effect_J','spatial_shift_fraction_of_frozen_effect','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
