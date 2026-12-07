"""Actual native multilevel finite-bank energy coupling, primal admission only."""
import hashlib,json,os,time,traceback,gc
from pathlib import Path
os.environ.update(JAX_PLATFORMS='cpu')
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import numpy as np
from scipy.optimize import brentq
from native_finite_energy_policy_v1 import simulation,install
from benchmarks.ad_demos.provenance import collect
ROOT=Path(__file__).resolve().parent;SP=ROOT/'native-finite-energy-primal-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=ROOT/'native-finite-energy-primal-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter()
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
R=dict(status='running',stage='setup',producer=ref(__file__),specification=ref(SP),policy=ref(ROOT/'native_finite_energy_policy_v1.py'),provenance=collect(dict(setup='native_finite_energy_tile_v1',device='cpu'),source_directory=OUT/'sources'),runs=[],checks=[],native_timesteps_requested=0,native_timesteps_completed=0,maximum_column_TS_solve_pairs_requested=0,AD_calls=0,production_sources_changed=False)
def save():
 R['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(R,indent=2)+'\n')
def check(name,passed,detail):
 R['checks'].append(dict(name=name,passed=bool(passed),detail=detail));save();assert passed,name
def snapshot(label,carry):
 p=OUT/(label+'.npz');np.savez_compressed(p,**{name:np.asarray(value) for name,value in carry.variables.items()});return ref(p)
def host(c):return {name:np.asarray(value) for name,value in c.variables.items()}
def scalar_energy(v,s):
 t=int(v['tau']);rho0=np.longdouble(s['rho_0']);grav=np.longdouble(s['grav']);h=v['dzt'].astype(np.longdouble);mask=v['maskT'][2:-2,2:-2];vol=v['area_t'][2:-2,2:-2,None].astype(np.longdouble)*h*mask
 from veros.core.density import linear_eq as eos
 density=-(np.longdouble(eos.betaT)*(v['temp'][2:-2,2:-2,:,t].astype(np.longdouble)-np.longdouble(eos.theta0))-np.longdouble(eos.betaS)*(v['salt'][2:-2,2:-2,:,t].astype(np.longdouble)-np.longdouble(eos.S0)))*np.longdouble(eos.rho0)
 potential=grav*np.sum(density*vol*v['zt'].astype(np.longdouble));kinetic=np.longdouble(0)
 for name,grid in [('u','U'),('v','V')]:kinetic+=rho0/2*np.sum(v['area_'+name][2:-2,2:-2,None].astype(np.longdouble)*h*v['mask'+grid][2:-2,2:-2]*v[name][2:-2,2:-2,:,t].astype(np.longdouble)**2)
 width=np.broadcast_to(v['dzw'].astype(np.longdouble),v['maskW'].shape).copy();width[...,-1]*=.5;wv=v['area_t'][...,None].astype(np.longdouble)*width*v['maskW'];tke=rho0*np.sum((wv*v['tke'][...,t])[2:-2,2:-2]);inventories=np.array([np.sum(v[name][2:-2,2:-2,:,t].astype(np.longdouble)*vol) for name in ('temp','salt')])
 return kinetic,potential,tke,inventories,wv
# An independent conservative dense system, with no native solver utilities.
def mix(old,kappa,h,distance,dt):
 matrix=np.eye(len(h))
 for k in range(len(h)-1):
  conductance=dt*kappa[k]/distance[k];a=conductance/h[k];b=conductance/h[k+1];matrix[k,k]+=a;matrix[k,k+1]-=a;matrix[k+1,k+1]+=b;matrix[k+1,k]-=b
 return np.linalg.solve(matrix,old)
def source_new(v):
 t=int(v['tau']);source=np.zeros_like(v['kappaM'],dtype=np.longdouble);nu=v['kappaM'].astype(np.longdouble);d=v['dzw'].astype(np.longdouble)
 for name,grid in [('u','U'),('v','V')]:
  face=np.zeros_like(source);vel=v[name][...,t].astype(np.longdouble)
  if grid=='U':visc=(nu[1:-2,1:-2,:-1]+nu[2:-1,1:-2,:-1])/2;mask=v['maskU'][1:-2,1:-2,1:]&v['maskU'][1:-2,1:-2,:-1]
  else:visc=(nu[1:-2,1:-2,:-1]+nu[1:-2,2:-1,:-1])/2;mask=v['maskV'][1:-2,1:-2,1:]&v['maskV'][1:-2,1:-2,:-1]
  face[1:-2,1:-2,:-1]=visc*((vel[1:-2,1:-2,1:]-vel[1:-2,1:-2,:-1])/d[:-1])**2*mask
  if grid=='U':face[2:-2]=(v['dxu'][2:-2,None,None].astype(np.longdouble)*face[2:-2]+v['dxu'][1:-3,None,None].astype(np.longdouble)*face[1:-3])/(2*v['dxt'][2:-2,None,None].astype(np.longdouble))
  else:face[:,2:-2]=(v['area_v'][:,2:-2,None].astype(np.longdouble)*face[:,2:-2]+v['area_v'][:,1:-3,None].astype(np.longdouble)*face[:,1:-3])/(2*v['area_t'][:,2:-2,None].astype(np.longdouble))
  source+=face
 return source

def audit(before,after,settings,label):
 a=host(before);b=host(after);old=int(a['tau']);new=int(b['tau']);dt=settings['dt_mom'];rho0=np.longdouble(settings['rho_0']);ke0,pe0,e0,iv0,wv=scalar_energy(a,settings);ke1,pe1,e1,iv1,_=scalar_energy(b,settings);source=source_new(b);q=np.longdouble(0)
 for name,grid in [('u','U'),('v','V')]:q+=rho0/2*np.sum(b['area_'+name][2:-2,2:-2,None].astype(np.longdouble)*b['dzt']*b['mask'+grid][2:-2,2:-2]*(b[name][2:-2,2:-2,:,new].astype(np.longdouble)-a[name][2:-2,2:-2,:,old].astype(np.longdouble))**2)
 supplied=rho0*dt*np.sum((source*wv)[2:-2,2:-2]);dissipation=rho0*dt*np.sum((b['tke_diss'].astype(np.longdouble)*wv)[2:-2,2:-2]);work=dt*b['kappaH'].astype(np.longdouble)*b['Nsqr'][...,new];work[...,-1]=0;work_total=rho0*np.sum((work*wv)[2:-2,2:-2]);available=b['tke'][...,old].astype(np.longdouble)+dt*source;gamma=settings['c_eps']*b['sqrttke'].astype(np.longdouble)/b['mxl'];bank_residual=(1+dt*gamma)*b['tke'][...,new]-available+work;wet=b['maskW'].copy();wet[:2]=wet[-2:]=False;wet[:,:2]=wet[:,-2:]=False;scale=np.maximum(np.maximum(abs(available),abs(work)),np.longdouble('1e-300'));bank_error=float(np.max(abs(bank_residual[wet])/scale[wet]));balance=(ke1-ke0)+(pe1-pe0)+(e1-e0)+q+dissipation;storage=abs(ke0)+abs(ke1)+abs(pe0)+abs(pe1)+abs(e0)+abs(e1)+abs(supplied)+abs(work_total)+abs(q)+abs(dissipation)+1;tol=np.longdouble(500)*np.finfo(float).eps*storage
 matrix_error=0.;root_error=0.;active=[];h=b['dzt'];distance=b['dzw'];nominal=b['kappaM']/b['Prandtlnumber']
 from veros.core.density import linear_eq as eos
 for x in range(2,4):
  for y in range(2,4):
   for tracer in ('temp','salt'):
    expected=mix(a[tracer][x,y,:,old],b['kappaH'][x,y],h,distance,dt);matrix_error=max(matrix_error,float(np.max(abs(expected-b[tracer][x,y,:,new]))))
   expected_u=mix(a['u'][x,y,:,old],.5*(b['kappaM'][x,y]+b['kappaM'][x+1,y]),h,distance,dt);matrix_error=max(matrix_error,float(np.max(abs(expected_u-b['u'][x,y,:,new]))))
   B=available[x,y,:-1].astype(float);nom=nominal[x,y];consuming=nom[:-1]>0
   def constraint(logfactor):
    factor=np.exp(logfactor);T=mix(a['temp'][x,y,:,old],nom*factor,h,distance,dt);S=mix(a['salt'][x,y,:,old],nom*factor,h,distance,dt);density=-(eos.betaT*(T-eos.theta0)-eos.betaS*(S-eos.S0))*eos.rho0;ns=-settings['grav']/settings['rho_0']*np.diff(density)/distance[:-1];cost=dt*nom[:-1]*factor*ns
    return float(np.max(((cost-B)/max(float(np.max(abs(B))),1e-300))[consuming])) if consuming.any() else -1.
   expected_factor=1. if constraint(0)<=0 else float(np.exp(brentq(constraint,-700.,0.,xtol=1e-12)))*(1-1e-10);got=float(np.mean((b['kappaH'][x,y]/np.where(nom>0,nom,1))[nom>0])) if consuming.any() else 1.;root_error=max(root_error,abs(got-expected_factor)/max(expected_factor,1e-300));active.append(got)
 historical=rho0*dt*np.sum((b['K_diss_v'].astype(np.longdouble)*wv)[2:-2,2:-2]);detail=dict(initial_energy_J=[float(ke0),float(pe0),float(e0)],final_energy_J=[float(ke1),float(pe1),float(e1)],physical_shear_work_J=float(supplied),BE_numerical_heat_J=float(q),TKE_dissipation_heat_J=float(dissipation),actual_PE_gain_J=float(pe1-pe0),flux_mixing_work_J=float(work_total),complete_energy_residual_J=float(balance),declared_recovery_bound_J=float(tol),relative_per_W_bank_residual=bank_error,maximum_native_dense_error=matrix_error,maximum_relative_root_error=root_error,accepted_factors=active,minimum_physical_TKE=float(np.min(b['tke'][2:-2,2:-2,:,new])),inventory_relative_errors=(abs(iv1-iv0)/np.maximum(abs(iv0),1)).astype(float).tolist(),historical_old_gradient_work_J=float(historical),historical_work_minus_physical_and_twice_BE_J=float(historical-supplied-2*q),transport_total_specific_bank_difference_J=float(rho0*np.sum((wv*(b['tke'][...,old]-a['tke'][...,old]))[2:-2,2:-2])))
 check(label+' nonnegative TKE and heat',detail['minimum_physical_TKE']>=0 and dissipation>=0 and q>=0,detail)
 check(label+' native kernels and independent root',matrix_error<=1e-11 and root_error<=1e-8,detail)
 check(label+' energy and finite bank balance',abs(balance)<=tol and abs((pe1-pe0)-work_total)<=tol and abs((ke0-ke1)-supplied-q)<=tol and bank_error<=500*np.finfo(float).eps,detail)
 check(label+' inventory and transport conservation',max(detail['inventory_relative_errors'])<=1e-12 and abs(detail['transport_total_specific_bank_difference_J'])<=tol,detail)
 return detail

def advance(model,prepared,carry,label,*,research):
 R['stage']=label;R['native_timesteps_requested']+=1;R['maximum_column_TS_solve_pairs_requested']+=200 if research else 4;assert R['native_timesteps_requested']<=21 and R['maximum_column_TS_solve_pairs_requested']<=4096;save();initial=snapshot(label+'-input',carry);final,_=prepared.step(carry);prepared.check_status(final);R['native_timesteps_completed']+=1;endpoint=snapshot(label+'-endpoint',final);settings=dict(model.state.settings.items());row=dict(label=label,initial=initial,endpoint=endpoint,settings=settings)
 if research:row['independent_checks']=audit(carry,final,settings,label)
 else:
  v=host(final);new=int(v['tau']);minimum=float(np.min(v['tke'][2:-2,2:-2,:,new]));row['expected_physical_failure']=dict(nonnegative_TKE_passed=minimum>=0,minimum_specific_TKE=minimum);check('unfunded native negative control is detected',minimum<0,row['expected_physical_failure'])
 R['runs'].append(row);save();return final
save()
try:
 model=simulation(prandtl=1.);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);advance(model,prepared,prepared.pack(model.state),'unfunded-native-control',research=False);del model,prepared;jax.clear_caches();gc.collect()
 policy=install();R['research_policy']={k:v for k,v in policy.items() if not callable(v)}
 for label,options,count in [('exhausted',dict(energy_multiplier=0.),1),('limited',dict(prandtl=1.),1),('shear_powered',dict(prandtl=1.,shear_amplitude=2.),1),('funded',dict(prandtl=10.),16)]:
  model=simulation(**options);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);carry=prepared.pack(model.state)
  for index in range(count):carry=advance(model,prepared,carry,label+'-'+str(index+1),research=True)
  del model,prepared,carry;jax.clear_caches();gc.collect()
 policy=install(transport_diffusivity=1e6);R['two_column_policy']={k:v for k,v in policy.items() if not callable(v)};model=simulation(prandtl=1.,shear_amplitude=2.,unequal_banks=True);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);advance(model,prepared,prepared.pack(model.state),'two_column_transport',research=True)
 R.update(status='measured',stage='native_primal_energy_complete',native_multilevel_primal_admission=True,derivative_admission=False,decision='Actual native multilevel research timesteps pass the declared primal/energy gates. Preserve the unfunded native negative control. Root/transport JVP/VJP, active-boundary and timestep-resolution checks remain before broader formulation claims; no global or production TKE adoption follows.')
except Exception as error:R.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:save()
print(json.dumps(dict(status=R['status'],stage=R['stage'],seconds=R['seconds'])),flush=True)
