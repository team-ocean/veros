"""Independent finite-volume and incremental-energy audit of native tile records."""
import ast,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[2]
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(x):
 assert ref(x['path'])['sha256']==x['sha256'];return Path(x['path'])
p=ROOT/'native-finite-energy-primal-v1-cpu/result.json';r=json.loads(p.read_text());assert r['status']=='measured' and r['native_timesteps_completed']==21 and r['maximum_column_TS_solve_pairs_requested']==4004;checked(r['producer']);checked(r['policy']);spec=json.loads(checked(r['specification']).read_text());assert all(x['passed'] for x in r['checks'])
source=REPO/'veros/core/density/linear_eq.py';assert ref(source)['sha256']==r['provenance']['source_sha256']['veros/core/density/linear_eq.py'];constants={}
for node in ast.parse(source.read_text()).body:
 if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),str(source),'eval'),{},constants)
betaT=np.longdouble(constants['betaT']);betaS=np.longdouble(constants['betaS']);rho_eos=np.longdouble(constants['rho0']);rows=[];counter=None
# Independent face operator: positive gradient flux, conservative divergence.
def column_residual(before,after,kappa,h,distance,dt):
 flux=np.longdouble(dt)*kappa[:-1]*(after[1:]-after[:-1])/distance[:-1];change=np.zeros_like(after);change[:-1]+=flux/h[:-1];change[1:]-=flux/h[1:];return after-before-change
for row in r['runs']:
 with np.load(checked(row['initial'])) as a,np.load(checked(row['endpoint'])) as b:
  t0=int(a['tau']);t1=int(b['tau']);s=row['settings'];dt=np.longdouble(s['dt_mom']);rho=np.longdouble(s['rho_0']);g=np.longdouble(s['grav']);h=a['dzt'].astype(np.longdouble);d=a['dzw'].astype(np.longdouble);vol=a['area_t'][2:-2,2:-2,None].astype(np.longdouble)*h*a['maskT'][2:-2,2:-2];ww=np.broadcast_to(d,b['maskW'].shape).copy();ww[...,-1]*=.5;wv=b['area_t'][...,None].astype(np.longdouble)*ww*b['maskW'];physical=np.s_[2:-2,2:-2]
  old_tke=a['tke'][2:-2,2:-2,:,t0].astype(np.longdouble);new_tke=b['tke'][2:-2,2:-2,:,t1].astype(np.longdouble)
  if row['label']=='unfunded-native-control':
   counter=dict(minimum_specific_TKE=float(new_tke.min()),nonnegative_physical_TKE_passed=bool(np.all(new_tke>=0)),negative_bank_deficit_J=float(-rho*np.sum(np.minimum(new_tke,0)*wv[physical])));assert not counter['nonnegative_physical_TKE_passed'];continue
  assert np.all(new_tke>=0);dT=b['temp'][2:-2,2:-2,:,t1].astype(np.longdouble)-a['temp'][2:-2,2:-2,:,t0].astype(np.longdouble);dS=b['salt'][2:-2,2:-2,:,t1].astype(np.longdouble)-a['salt'][2:-2,2:-2,:,t0].astype(np.longdouble);pe_change=g*rho_eos*np.sum((-betaT*dT+betaS*dS)*vol*a['zt'].astype(np.longdouble));ke_change=np.longdouble(0);qBE=np.longdouble(0);shear=np.longdouble(0)
  for name,grid in [('u','U'),('v','V')]:
   old=a[name][2:-2,2:-2,:,t0].astype(np.longdouble);new=b[name][2:-2,2:-2,:,t1].astype(np.longdouble);velocity_vol=b['area_'+name][2:-2,2:-2,None].astype(np.longdouble)*h*b['mask'+grid][2:-2,2:-2];delta=new-old;ke_change+=rho/2*np.sum(delta*(new+old)*velocity_vol);qBE+=rho/2*np.sum(delta**2*velocity_vol)
   viscosity=(b['kappaM'][2:-2,2:-2,:-1].astype(np.longdouble)+(b['kappaM'][3:-1,2:-2,:-1] if grid=='U' else b['kappaM'][2:-2,3:-1,:-1]).astype(np.longdouble))/2;wet=b['mask'+grid][2:-2,2:-2,1:]&b['mask'+grid][2:-2,2:-2,:-1];shear+=rho*dt*np.sum(b['area_'+name][2:-2,2:-2,None].astype(np.longdouble)*viscosity*(new[...,1:]-new[...,:-1])**2/d[:-1]*wet)
  delta_tke=rho*np.sum((new_tke-old_tke)*wv[physical]);heat=rho*dt*np.sum(b['tke_diss'][2:-2,2:-2].astype(np.longdouble)*wv[physical]);balance=ke_change+pe_change+delta_tke+qBE+heat;assert heat>=0 and qBE>=0
  nominal=b['kappaM'][2:-2,2:-2].astype(np.longdouble)/b['Prandtlnumber'][2:-2,2:-2];fractions=np.ones_like(nominal);np.divide(b['kappaH'][2:-2,2:-2],nominal,out=fractions,where=nominal>0);percolumn_spread=np.max(fractions,axis=-1)-np.min(fractions,axis=-1);assert np.max(percolumn_spread)<1e-12
  T=b['temp'][2:-2,2:-2,:,t1].astype(np.longdouble);S=b['salt'][2:-2,2:-2,:,t1].astype(np.longdouble);N=g*rho_eos/rho*(betaT*np.diff(T,axis=-1)-betaS*np.diff(S,axis=-1))/d[:-1];work=np.zeros_like(new_tke);work[...,:-1]=dt*b['kappaH'][2:-2,2:-2,:-1]*N;flux_work=rho*np.sum(work*wv[physical]);tol=np.longdouble(row['independent_checks']['declared_recovery_bound_J']);assert abs(balance)<=tol and abs(pe_change-flux_work)<=tol and abs(ke_change+shear+qBE)<=tol
  # Validate accepted native T/S and velocity equations independently of dense solve.
  maximum_residual=0.;maximum_row_norm=1.
  for x in range(2,4):
   for y in range(2,4):
    for name in ('temp','salt'):
     old=a[name][x,y,:,t0].astype(np.longdouble);new=b[name][x,y,:,t1].astype(np.longdouble);kap=b['kappaH'][x,y].astype(np.longdouble);maximum_residual=max(maximum_residual,float(np.max(abs(column_residual(old,new,kap,h,d,dt)))));rates=dt*kap[:-1]/d[:-1];maximum_row_norm=max(maximum_row_norm,float(1+2*np.max(np.pad(rates/h[:-1],(0,1))+np.pad(rates/h[1:],(1,0)))))
    old=a['u'][x,y,:,t0].astype(np.longdouble);new=b['u'][x,y,:,t1].astype(np.longdouble);kap=(b['kappaM'][x,y].astype(np.longdouble)+b['kappaM'][x+1,y])/2;maximum_residual=max(maximum_residual,float(np.max(abs(column_residual(old,new,kap,h,d,dt)))))
  assert maximum_residual<=1e-11*maximum_row_norm
  advective_increment=max(float(np.max(abs(b[name][2:-2,2:-2,:,t0]))*dt) for name in ('dtemp','dsalt'));assert advective_increment<=1e-11
  # Native old slot contains the transported banks used by coefficient selection.
  transported=b['tke'][2:-2,2:-2,:,t0].astype(np.longdouble);transport_error=float(rho*np.sum((transported-old_tke)*wv[physical]));assert abs(transport_error)<=tol
  if row['label']=='two_column_transport':
   beta=2*dt*np.longdouble('1e6')/np.longdouble(a['dxt'][2])**2;expected=((1+beta)*old_tke+beta*old_tke[::-1])/(1+2*beta);np.testing.assert_allclose(transported,expected,rtol=1e-12,atol=0);assert np.all(transported>=0)
  inventories=[float(np.sum(change*vol)) for change in (dT,dS)];initial_inventory=[float(np.sum(a[name][2:-2,2:-2,:,t0].astype(np.longdouble)*vol)) for name in ('temp','salt')];assert max(abs(inventories[i])/max(abs(initial_inventory[i]),1) for i in range(2))<=1e-12
  historical=rho*dt*np.sum(b['K_diss_v'][2:-2,2:-2].astype(np.longdouble)*wv[physical]);assert abs(historical-shear-2*qBE)<=tol
  rows.append(dict(label=row['label'],minimum_specific_TKE=float(new_tke.min()),incremental_energy_residual_J=float(balance),recovery_bound_J=float(tol),PE_gain_minus_flux_work_J=float(pe_change-flux_work),KE_loss_minus_shear_and_BE_J=float(-ke_change-shear-qBE),native_equation_maximum_residual=maximum_residual,maximum_advective_increment=advective_increment,physical_shear_J=float(shear),BE_heat_J=float(qBE),TKE_heat_J=float(heat),transport_energy_error_J=transport_error,accepted_factor_range=[float(fractions.min()),float(fractions.max())]))
assert len(rows)==20 and counter is not None and sum(x['label'].startswith('funded-') for x in rows)==16
result=dict(status='passed',producer=ref(__file__),parent=ref(p),guard=ref(ROOT/'native-finite-energy-primal-v1-cpu-guard.json'),native_timesteps=21,research_timesteps=20,negative_native_control=counter,research_results=rows,original_native_failure_preserved=True,new_ocean_steps=0,new_AD_calls=0,decision='The actual native linear-EOS multilevel formulation passes this primal energy prerequisite, including16consecutive homogeneous steps andoneconservative two-column transport step. Physical new-gradient work and BE damping are distinct. Root/transport derivative, active-boundary, temporal-resolution and broader physical-work pathways remain open; no default/global TKE adoption follows.')
(ROOT/'native-finite-energy-primal-v1-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='research_results'},indent=2))
