"""Four-to-eight-cell first-interval screen after two-cell circulation quadrature failure."""
from pathlib import Path
import ast,hashlib,json,time,traceback
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from scipy.optimize import root
from background_joint_transport_spatial_oracle_v1 import verify_at_coefficient
B=Path(__file__).resolve().parent;SP=B/'background-joint-transport-spatial-resolved-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'background-joint-transport-spatial-resolved-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,native_steps=0,AD_calls=0,local_roots=0,residual_evaluations=0,solutions=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(okay,name):result['checks']+=1;assert bool(okay),name
try:
 checked(SPEC['producer']);checked(SPEC['oracle']);spatial=json.loads(checked(SPEC['parent']).read_text());intervention=json.loads(checked(SPEC['intervention']).read_text());check(spatial['status']=='verified' and not spatial['spatial_screen_passed'] and intervention['fraction_of_original_spatial_shift_persisting_without_TKE_advection']>.99,'verified two-cell fixture discrimination')
 primary=json.loads(checked(spatial['specification']).read_text());native=json.loads(checked(primary['parent']).read_text());s=native['settings'];crit=primary['physical_criteria'];a=read(native['cases'][0]['initial']);base=read(primary['unperturbed_initial']);CONSTANTS=dict(zt=a['zt'],zw=a['zw'],depth=a['ht'][2,2])
 for item,names in [(primary['cn_helper'],{'cn'}),(SPEC['spatial_helper'],{'stratification','fixture','evaluate','physical'})]:
  source=checked(item);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
 for control in (1.,1.001):
  coarse=next(v for v in spatial['solutions'] if v['nx']==4 and v['control']==control);data=fixture(a,base,8,control,s);xp=(np.arange(4)-.5)*50000.;xc=(np.arange(8)-.5)*25000.;kg=np.array(coarse['viscosity']);guess=np.stack([np.interp(xc,xp,kg[:,j],period=200000.) for j in range(4)],axis=1);result['local_roots']+=1
  mode_energy=s['rho_0']/2*np.sum(data['u_mode'].astype(LD)**2*LD(data['dx']*data['cross'])*data['h'].astype(LD));check(abs(mode_energy-coarse['initial_circulation_mode_kinetic_energy_J'])<=500*np.finfo(float).eps*mode_energy,'four/eight mode kinetic energy quadrature already agrees')
  def residual(z):
   result['residual_evaluations']+=1;assert result['residual_evaluations']<=SPEC['budget']['maximum_residual_evaluations'],'resolved-pair residual cap';k=guess*z.reshape(8,4);v=evaluate(data,s,k);return ((k-v['target'])/guess).ravel()
  def jacobian(z):
   columns=[]
   for axis in range(32):point=z.astype(complex);point[axis]+=1j*1e-20;columns.append(residual(point).imag/1e-20)
   return np.stack(columns,axis=1)
  solved=root(residual,np.ones(32),jac=jacobian,method='hybr',options=dict(xtol=1e-11,maxfev=64));k=guess*solved.x.reshape(8,4);values=evaluate(data,s,k);summary=physical(data,s,k,values,crit);entry=dict(nx=8,control=control,solver_success=bool(solved.success),**summary);entry['independent_oracle']=verify_at_coefficient(a,base,entry,s,crit,cn);result['solutions'].append(entry)
 check(result['local_roots']==2,'exactly two eight-cell local roots');coarse_effect=spatial['first_interval_responses_J']['4'];fine_effect=result['solutions'][1]['mixing_work_J']-result['solutions'][0]['mixing_work_J'];shift=fine_effect-coarse_effect;fraction=abs(shift)/abs(SPEC['frozen_four_cell_effect_J']);passed=bool(fraction<=SPEC['maximum_effect_relative_spatial_fraction'])
 result.update(status='verified',resolved_pair_screen_passed=passed,four_cell_effect_J=coarse_effect,eight_cell_effect_J=fine_effect,response_shift_J=shift,spatial_shift_fraction_of_four_cell_effect=fraction,maximum_effect_relative_spatial_fraction=SPEC['maximum_effect_relative_spatial_fraction'],decision='Four-to-eight paired reference passes its effect-relative spatial screen; only a separately verified larger native fixture becomes actionable.' if passed else 'Four-cell response also fails the paired spatial screen despite matching circulation energy; do not build a larger native trajectory from this unresolved fixture yet.',scope='Two new8cellroots,2saved4cellroots reused, fixed original declared positive smooth energy/velocity continuation and first-interval+.001circulation control. Original physical criteria and independent quadrature/directflux/ODEchecks. One paired screen, not continuum convergence; no native finer-grid, derivative, longer or adoption claim.')
except Exception:result.update(status='failed',error=traceback.format_exc())
finally:
 result.update(producer=ref(__file__),specification=ref(SP),seconds=time.perf_counter()-START);OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','local_roots','residual_evaluations','resolved_pair_screen_passed','four_cell_effect_J','eight_cell_effect_J','spatial_shift_fraction_of_four_cell_effect','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
