"""Counterfactual first-interval spatial response with only TKEadvection omitted."""
from pathlib import Path
import ast,hashlib,json,time,traceback
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from scipy.optimize import root
from background_joint_transport_spatial_oracle_v1 import verify_at_coefficient
B=Path(__file__).resolve().parent;SP=B/'background-joint-transport-spatial-intervention-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'background-joint-transport-spatial-intervention-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,native_steps=0,AD_calls=0,local_roots=0,residual_evaluations=0,solutions=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(okay,name):result['checks']+=1;assert bool(okay),name
try:
 checked(SPEC['producer']);checked(SPEC['oracle']);spatial=json.loads(checked(SPEC['parent']).read_text());check(spatial['status']=='verified' and not spatial['spatial_screen_passed'] and json.loads(checked(SPEC['verification']).read_text())['status']=='verified','independently verified spatial failure')
 primary=json.loads(checked(spatial['specification']).read_text());native=json.loads(checked(primary['parent']).read_text());coarse=json.loads(checked(SPEC['coarse_reference']).read_text());s=native['settings'];crit=primary['physical_criteria'];a=read(native['cases'][0]['initial']);base=read(primary['unperturbed_initial']);CONSTANTS=dict(zt=a['zt'],zw=a['zw'],depth=a['ht'][2,2])
 for item,names in [(primary['cn_helper'],{'cn'}),(SPEC['spatial_helper'],{'stratification','fixture','evaluate','physical'})]:
  source=checked(item);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
 for control in (1.,1.001):
  data=fixture(a,base,4,control,s);data['up']=np.zeros_like(data['up']);data['center']=np.zeros_like(data['center']);guess=np.array(next(v for v in spatial['solutions'] if v['nx']==4 and v['control']==control)['viscosity']);result['local_roots']+=1
  def residual(z):
   result['residual_evaluations']+=1;assert result['residual_evaluations']<=SPEC['budget']['maximum_residual_evaluations'],'intervention residual cap';k=guess*z.reshape(4,4);v=evaluate(data,s,k);return ((k-v['target'])/guess).ravel()
  def jacobian(z):
   columns=[]
   for axis in range(16):point=z.astype(complex);point[axis]+=1j*1e-20;columns.append(residual(point).imag/1e-20)
   return np.stack(columns,axis=1)
  solved=root(residual,np.ones(16),jac=jacobian,method='hybr',options=dict(xtol=1e-11,maxfev=64));k=guess*solved.x.reshape(4,4);values=evaluate(data,s,k);summary=physical(data,s,k,values,crit);entry=dict(nx=4,control=control,solver_success=bool(solved.success),**summary);entry['independent_oracle']=verify_at_coefficient(a,base,entry,s,crit,cn,operator_mode='omitted');result['solutions'].append(entry)
 check(result['local_roots']==2,'exactly two finer counterfactual roots')
 coarse_effect=coarse['first_interval_circulation_responses_J']['omitted'];fine_effect=result['solutions'][1]['mixing_work_J']-result['solutions'][0]['mixing_work_J'];retained=fine_effect-coarse_effect;total=spatial['response_shift_J'];interaction=total-retained
 result.update(status='verified',coarse_omitted_response_J=coarse_effect,finer_omitted_response_J=fine_effect,spatial_shift_without_TKE_advection_J=retained,original_spatial_shift_with_TKE_advection_J=total,remaining_TKE_advection_interaction_J=interaction,fraction_of_original_spatial_shift_persisting_without_TKE_advection=abs(retained)/abs(total),initial_circulation_energy_quadrature_finer_to_coarse=.5,decision='Most of the spatial response discrepancy persists when only TKEadvection is removed; coarse circulation/source quadrature is a broader fixture obstacle.' if abs(retained)>.5*abs(total) else 'The added TKEadvection explains most of the observed spatial response discrepancy; prioritize its spatial discretization.',scope='Two independently verified finer counterfactual local roots, original positive/energy/CN/source/moment criteria. Coarse omitted-transport roots reused exactly. This intervention excludes TKEadvection as the sole origin; it does not uniquely apportion remaining source, nonlinear constitutive or grid quadrature contributions. No control-energy renormalization or physical/default adoption.')
except Exception:result.update(status='failed',error=traceback.format_exc())
finally:
 result.update(producer=ref(__file__),specification=ref(SP),seconds=time.perf_counter()-START);OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','local_roots','residual_evaluations','finer_omitted_response_J','fraction_of_original_spatial_shift_persisting_without_TKE_advection','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
