"""Saved-state energy discriminator for the native closed-water opening."""
import ast
import hashlib
import json
import time
import traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent
SP=B/'wet-event-energy-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'wet-event-energy-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
r=dict(status='running',checks=0,model_calls=0,geometry_calls=0,AD_calls=0,GPU_calls=0,events=[])
def checked(i):
 p=Path(i['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==i['sha256'];return p
def check(c,n):r['checks']+=1;assert bool(c),n
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def scalar_constants(path):
 scope={}
 for n in ast.parse(path.read_text()).body:
  if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
   try:scope[n.targets[0].id]=eval(compile(ast.Expression(n.value),str(path),'eval'),{'__builtins__':{}},scope)
   except (NameError,TypeError):pass
 return scope
try:
 for i in S['sources'].values():checked(i)
 parent=json.loads(checked(S['parent']).read_text());verification=json.loads(checked(S['parent_verification']).read_text());check(parent['status']=='measured_native_closed_water' and verification['status']=='verified_native_closed_water','verified parent events')
 constants=scalar_constants(checked(S['sources']['linear_eos']));g=LD(str(parent['gravity']));rho=LD(str(constants['rho0']));betaT=LD(str(constants['betaT']));betaS=LD(str(constants['betaS']));T0=LD(str(constants['theta0']));S0=LD(str(constants['S0']));check(g==LD(str(constants['grav'])) and rho==1024,'matched EOS/gravity conventions');r['units']={'water_volume':'m3','all_other_terms':'J'};r['constants']={k:float(v) for k,v in dict(gravity=g,reference_density=rho,betaT=betaT,betaS=betaS,T0=T0,S0=S0).items()}
 def interior(a,n):return a[n][2:-2,2:-2].astype(LD)
 def measures(a,grid):return interior(a,'area_'+grid.lower())[...,None]*a['dzt'].astype(LD)*interior(a,'hfac'+grid)
 def fields(a,region):
  mask=region[...,None,None];vt=measures(a,'T');area=interior(a,'area_t');wet=interior(a,'maskT')[...,-1];eta=interior(a,'psi')/g
  anomaly=rho*(-betaT*(interior(a,'temp')-T0)+betaS*(interior(a,'salt')-S0))*interior(a,'maskT')[...,None]
  Hd=g*a['zt'].astype(LD)[None,None,:,None]*anomaly/rho
  check(np.all(abs(interior(a,'rho')-anomaly)<=1e-11*(1+abs(anomaly))),'independent linear density equation')
  check(np.all(abs(interior(a,'Hd')-Hd)<=1e-11*(1+abs(Hd))),'independent nominal-depth dynamic enthalpy')
  kinetic=np.zeros(3,dtype=LD)
  for name,grid in [('u','U'),('v','V')]:kinetic+=rho/2*np.sum(measures(a,grid)[...,None]*interior(a,name)**2*mask,axis=(0,1,2),dtype=LD)
  enthalpy=rho*np.sum(vt[...,None]*interior(a,'Hd')*mask,axis=(0,1,2),dtype=LD)
  enthalpy_equation=rho*np.sum(vt[...,None]*Hd*mask,axis=(0,1,2),dtype=LD)
  surface=rho*g/2*np.sum((area*wet*region)[...,None]*eta**2,axis=(0,1),dtype=LD)
  H=np.sum(interior(a,'hfacT')*a['dzt'].astype(LD),axis=2,dtype=LD)
  reference_below=-rho*g/2*np.sum(area*region*H**2,dtype=LD)
  # Independent occupied interval quadrature, including a changed vertical datum.
  upper=a['zw'].astype(LD)[None,None,:];width=a['dzt'].astype(LD)*interior(a,'hfacT');lower=upper-width
  below_cells=rho*g*np.sum(measures(a,'T')*(upper+lower)/2*region[...,None],dtype=LD)
  check(abs(reference_below-below_cells)<=500*np.finfo(LD).eps*(1+abs(reference_below)),'independent occupied-interval background potential')
  volume=np.sum(vt*region[...,None],dtype=LD)+np.sum((area*wet*region)[...,None]*eta,axis=(0,1),dtype=LD)
  check(np.all(abs(enthalpy-enthalpy_equation)<=500*np.finfo(float).eps*(1+abs(enthalpy))),'saved/native enthalpy sum matches separate EOS formula')
  return dict(kinetic=kinetic,native_dynamic_enthalpy=enthalpy,linear_surface_potential=surface,native_diagnostic_plus_surface=kinetic+enthalpy+surface,reference_density_gravitational=reference_below+surface,reference_below_zero=np.repeat(reference_below,3),water_volume=volume)
 def values(d):return {k:[float(x) for x in v] for k,v in d.items()}
 for event in parent['events']:
  if event['mode']!='closed':continue
  a=load(parent['initials'][event['seed']]);b=load(event['arrays']);rows=[]
  for name,region in [('joined',np.broadcast_to(np.arange(8)[:,None]<6,(8,10))),('remote',np.broadcast_to(np.arange(8)[:,None]>=6,(8,10)))]:
   before,after=fields(a,region),fields(b,region);delta={n:after[n]-before[n] for n in before};bounds={n:500*np.finfo(float).eps*(1+abs(before[n])+abs(after[n])) for n in before};closed={n:bool(np.all(abs(delta[n])<=bounds[n])) for n in ['kinetic','native_diagnostic_plus_surface','reference_density_gravitational']}
   if name=='remote' or event['depth_m']==0:check(all(np.all(abs(delta[n])<=bounds[n]) for n in delta),'unchanged region/event energies')
   else:
    area=LD(400000000);d=LD(str(event['depth_m']));levels=np.asarray(S['pressure_seeds_m'][event['seed']],dtype=LD);eta=(40*levels-d)/41
    analytic_below=-rho*g*area*d*d/2;analytic_surface=rho*g*area/2*(41*eta**2-40*levels**2)
    check(np.all(abs(delta['reference_below_zero']-analytic_below)<=500*np.finfo(float).eps*abs(analytic_below)),'analytic newly excavated reference column')
    check(np.all(abs(delta['linear_surface_potential']-analytic_surface)<=500*np.finfo(float).eps*(1+abs(analytic_surface))),'analytic changed surface energy')
    # Equal water storage makes the energy change independent of a vertical datum shift.
    shifted=delta['reference_density_gravitational']+rho*g*LD(1000)*delta['water_volume']
    check(np.all(abs(shifted-delta['reference_density_gravitational'])<=bounds['reference_density_gravitational']),'datum-independent reference-density energy change under conserved water')
    # Separate second-moment prediction of the kinematic remap, not the producer inventory assertion.
    predicted=np.zeros(3,dtype=LD)
    for field,grid in [('u','U'),('v','V')]:
     vo,vn=measures(a,grid)*region[...,None],measures(b,grid)*region[...,None];old=interior(a,field);V0,V1=vo.sum(dtype=LD),vn.sum(dtype=LD);I=np.sum(vo[...,None]*old,axis=(0,1,2),dtype=LD);retained=(vo.sum(2)>0)[...,None];newonly=(vn>0)&~retained
     expected=np.where(retained[...,None],old*(V0/V1),(I/V1)[None,None,None,:])*(vn>0)[...,None]
     check(np.all(abs(interior(b,field)[region]-expected[region])<=1e-12*(1+abs(expected[region]))),'independent momentum remap field')
     predicted+=rho/2*(np.sum(vn[...,None]*expected**2,axis=(0,1,2),dtype=LD)-np.sum(vo[...,None]*old**2,axis=(0,1,2),dtype=LD))
    check(np.all(abs(delta['kinetic']-predicted)<=500*np.finfo(float).eps*(1+abs(before['kinetic'])+abs(after['kinetic']))),'independent remap second-moment energy')
   rows.append(dict(region=name,before=values(before),after=values(after),change=values(delta),roundoff_bounds=values(bounds),unforced_energy_closed=closed))
  r['events'].append(dict(seed=event['seed'],depth_m=event['depth_m'],budgets=rows))
 opening=[x for e in r['events'] if e['depth_m']==75 for x in e['budgets'] if x['region']=='joined'];check(len(opening)==2,'both opening pressure seeds')
 nonzero=all(not x['unforced_energy_closed']['native_diagnostic_plus_surface'] and not x['unforced_energy_closed']['reference_density_gravitational'] for x in opening)
 r.update(status='verified_unforced_energy_counterexample' if nonzero else 'energy_closure_unresolved',unforced_energy_admissible=False if nonzero else None,parent=S['parent'],specification=dict(path=str(SP),sha256=hashlib.sha256(SP.read_bytes()).hexdigest()),scope='Separate native KE+dynamic-enthalpy+linear-surface diagnostic and exact reference-density gravitational contribution. Their values are not interchangeable. No total variable-density physical potential, sediment energy, heat, dissipation closure or measured excavation work is claimed. A zero-source, zero-work event fails these nonzero-change tests; assigning work equal to a residual would be accounting, not independent physical validation.')
except Exception as e:r.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
r['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:r.get(k) for k in ('status','checks','seconds','error')}),flush=True)
if r['status'] not in ('verified_unforced_energy_counterexample','energy_closure_unresolved'):raise SystemExit(1)
