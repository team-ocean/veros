"""Independent energy/work/heat checks of source-free capped TKE moments."""
from pathlib import Path
import hashlib,json,time,traceback
import numpy as np
from scipy.integrate import solve_ivp,quad
from capped_tke_scalar_moments_v1 import interval
B=Path(__file__).resolve().parent;SP=B/'background-capped-scalar-moments-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'background-capped-scalar-moments-v2.json';assert not OUT.exists();START=time.perf_counter()
result=dict(status='running',checks=0,native_steps=0,AD_calls=0,roots_solved=0,cases=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item,item['path'];return Path(item['path'])
def check(okay,name):result['checks']+=1;assert bool(okay),name
try:
 checked(SPEC['producer']);checked(SPEC['primitive']);checked(SPEC['native_TKE_source']);cap=json.loads(checked(SPEC['cap_reference']).read_text());check(cap['status']=='verified' and not cap['continuum_inactive_cap_gate_passed'],'verified upper-cap activation at fixed continuum peak')
 native=json.loads(checked(SPEC['parent']).read_text());settings=native['settings'];level=cap['limiting_interface'];energy=cap['peak_energy'];length=cap['geometric_length_limits_m'][level];crit=cap['cap_activation_energy'];ck=settings['c_k'];ce=settings['c_eps'];n=2*crit/length**2;eps=np.finfo(float).eps;floor=settings['mxl_min'];gamma=ce*np.sqrt(n/2);a=ck*length*n;b=ce/length
 crossing=quad(lambda e:1/(a*np.sqrt(e)+b*e**1.5),crit,energy,epsabs=1e-13,epsrel=1e-13)[0]
 for dt in SPEC['horizons_seconds']:
  exact=interval(energy,n,length,ck,ce,dt)
  def coefficients(e):
   root=np.sqrt(e);mix=max(floor,min(np.sqrt(2*e/n),length));kappa=min(settings['kappaM_max'],ck*mix*root);old_rate=ce*root/mix;loss=(max(old_rate,gamma) if settings['enable_tke_positive_diffusion'] else old_rate)*e;return kappa,loss
  def rhs(t,y):
   kappa,loss=coefficients(y[0]);return [-kappa*n-loss,y[0],kappa*n,loss]
  ode=solve_ivp(rhs,(0,dt),[energy,0.,0.,0.],method='DOP853',rtol=1e-13,atol=1e-17,max_step=dt/32)
  check(ode.success and np.all(ode.y[0]>=0),'independent ODEpositive endpoint history')
  actual=np.array([exact['endpoint'],exact['mean_energy'],exact['work'],exact['heat']]);other=np.array([ode.y[0,-1],ode.y[1,-1]/dt,ode.y[2,-1],ode.y[3,-1]])
  check(np.allclose(actual,other,rtol=1e-11,atol=1e-16),'original independent moment accuracy')
  check(abs(exact['bank_defect'])<=500*eps*energy and abs(energy-ode.y[0,-1]-ode.y[2,-1]-ode.y[3,-1])<=500*eps*energy,'original500epsenergy/work/heat bank identity')
  check(min(exact['endpoint'],exact['mean_energy'],exact['mean_viscosity'],exact['work'],exact['heat'])>=0,'strict nonnegative scalar moments')
  check(exact['endpoint']>n*floor*floor/2 and exact['mean_viscosity']<settings['kappaM_max'],'lower floor and viscosity bound inactive in this isolated case')
  expected_capped=min(dt,crossing);check(abs(exact['capped_seconds']-expected_capped)<=1e-11,'independent quadrature transition time')
  if dt<crossing:check(exact['endpoint']>crit and exact['capped_seconds']==dt,'original fine interval remains capped')
  else:check(exact['endpoint']<crit and 0<exact['capped_seconds']<dt,'original three-interval horizon crosses to free length')
  uncapped_endpoint=energy*np.exp(-(ck*np.sqrt(2/n)*n+gamma)*dt);uncapped_mean=(energy-uncapped_endpoint)/((ck*np.sqrt(2/n)*n+gamma)*dt);old_mean_formula=ck*np.sqrt(2/n)*exact['mean_energy']
  check(abs(old_mean_formula-exact['mean_viscosity'])>1e-10,'capped branch requires viscosity moment, not free-length mean-energy formula')
  result['cases'].append(dict(dt_seconds=dt,exact=exact,ODE_endpoint=float(ode.y[0,-1]),maximum_moment_absolute_difference=float(np.max(abs(actual-other))),independent_transition_seconds=crossing,old_free_length_formula_viscosity=old_mean_formula,relative_old_formula_viscosity_error=(old_mean_formula-exact['mean_viscosity'])/exact['mean_viscosity'],uncapped_counterfactual_endpoint=uncapped_endpoint,uncapped_counterfactual_mean=uncapped_mean))
 check(result['cases'][0]['exact']['capped_seconds']==SPEC['horizons_seconds'][0] and result['cases'][1]['exact']['capped_seconds']<SPEC['horizons_seconds'][1],'two distinct original-horizon regimes verified')
 result.update(status='verified',actual_positive_diffusion_flag=settings['enable_tke_positive_diffusion'],capped_scalar_moments_verified=True,decision='The actual upper-cap law has positive energy/work/heat moments through the cap transition. The uncapped viscosity-from-mean-energy formula is invalid there; a coupled capped reference must integrate viscosity and heat moments explicitly.',scope='Source-free isolated bank at the original fixed continuum peak, fixedNsqr/upper geometric length and native constitutive cap/dissipation formulas. Exact analytic moments versus independent DOP853and transition-time quadrature. No physical source, spatial import, coupled CN/root, native timestep/derivative or physical-adoption claim. Original inactive-cap condition stays failed for the uncapped continuation; no criterion is relaxed.')
except Exception:result.update(status='failed',error=traceback.format_exc())
finally:
 result.update(producer=ref(__file__),specification=ref(SP),seconds=time.perf_counter()-START);OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','checks','capped_scalar_moments_verified','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
