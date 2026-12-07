"""Five original native coupled roots against independent capped physical references."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import ast,json,hashlib,time,traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from capped_tke_coupled_moments_v1 import conditional as reference_conditional
from native_capped_coupled_map_v1 import conditional
B=Path(__file__).resolve().parent;SP=B/'native-capped-coupled-primal-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-capped-coupled-primal-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],native_conditional_calls=0,local_roots=0,AD_calls=0,native_ocean_steps=0,cases=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(okay,name):report['checks'].append(dict(name=name,passed=bool(okay)));save();assert bool(okay),name

def arrays(label,values):
 p=OUT/(label+'.npz');assert not p.exists();np.savez_compressed(p,**values);return ref(p)
try:
 checked(SPEC['producer']);checked(SPEC['map']);checked(SPEC['primitive']);verified=json.loads(checked(SPEC['component_verification']).read_text());check(verified['cases'][1]['native_Taylor_passed'] and not verified['cases'][0]['native_Taylor_passed'],'conditional analytic sensitivity and retained precision-limited Taylor evidence')
 source=json.loads(checked(SPEC['source_specification']).read_text());native=json.loads(checked(source['native_configuration']).read_text());s=native['settings'];a=read(native['cases'][0]['initial']);base=read(source['unperturbed_initial']);reference=json.loads(checked(SPEC['reference']).read_text());baseline=read(reference['baseline']);crit=SPEC['physical_criteria'];CONSTANTS=dict(zt=a['zt'])
 for item,names in [(source['fixture_helper'],{'fixture','stratification'}),(source['direction_helper'],{'circulation_direction'}),(SPEC['cn_helper'],{'cn'}),(SPEC['physical_oracle'],{'physical'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 data=fixture(a,base,64,1.,s);direction=circulation_direction(data,s);limits=np.array([40.,100.,160.,80.]);e=dict(energy=data['energy'],incoming_u=data['u'],u_direction=direction['u'],pre_temp=data['pre']['temp'],pre_salt=data['pre']['salt'],pre_temp_direction=direction['pre']['temp'],pre_salt_direction=direction['pre']['salt'],transport=data['up'],transport_direction=direction['up'],h=data['h'],d=data['d'],width=data['width'],limits=limits,parameters=np.array([s['c_k'],s['c_eps'],s['mxl_min'],s['kappaM_max'],float(s['enable_tke_positive_diffusion'])]),dt_seconds=np.array(s['dt_mom']),forcing_temp=data['forcing']['temp'],forcing_salt=data['forcing']['salt'],grav=np.array(s['grav']),alpha_tke=np.array(s['alpha_tke']))
 report['environment']=arrays('environment',e);report['settings']=s;device=jax.tree.map(jnp.asarray,e);compiled=jax.jit(conditional);host=lambda values:jax.tree.map(lambda v:np.asarray(v.block_until_ready()),values)
 points=[dict(control=1.,epsilon=0.,sign=0)]+reference['FD']
 for index,point in enumerate(points):
  control=point['control'];delta=control-1.;k=baseline['coefficient'].copy();row=dict(control=control,epsilon=point['epsilon'],sign=point['sign'],iterations=[]);report['cases'].append(row);report['local_roots']+=1
  for iteration in range(SPEC['budget']['maximum_fixed_point_iterations']):
   report['native_conditional_calls']+=1;check(report['native_conditional_calls']<=SPEC['budget']['native_conditional_calls'],'native moment budget');v=host(compiled(jnp.asarray(k),jnp.asarray(delta),device));error=float(np.max(abs(k-v['mean_viscosity'])/np.maximum(k,v['mean_viscosity'])));row['iterations'].append(dict(relative_residual=error,accepted=int(v['accepted']),rejected=int(v['rejected']),status=int(v['status'])));save();check(v['status']==0 and v['time']==s['dt_mom'] and v['minimum_stage_energy']>=0,'native conditional completed nonnegative trajectory')
   if error<=SPEC['root_iteration_relative_tolerance']:break
   k=v['mean_viscosity']
  check(error<=SPEC['root_iteration_relative_tolerance'],'bounded native coupled fixed point converged');row['coefficient']=arrays('coefficient-'+str(index),dict(coefficient=k));row['output']=arrays('output-'+str(index),v);current=fixture(a,base,64,control,s);independent=reference_conditional(current,s,k,cn,limits,method='RK45');physical_summary=physical(current,s,k,independent,crit,limits)
  mapping=dict(endpoint='end',mean_energy='mean',mean_viscosity='target',mean_heat='heat',temp='temp',salt='salt',u='u',nmid='nmid',production='production',transport='transport',stress='stress');errors={}
  for n,other in mapping.items():
   check(np.allclose(v[n],independent[other],rtol=1e-11,atol=1e-16),'native coupled '+n+' independent reference parity');errors[n]=float(np.max(abs(v[n]-independent[other])))
  dt=L(s['dt_mom']);n=v['nmid'].astype(L).copy();n[:,-1]=0;flow=(dt*v['transport'].astype(L)@v['mean_energy'].astype(L).ravel()).reshape(k.shape);balance=data['energy'].astype(L)+dt*v['production'].astype(L)+flow-v['endpoint'].astype(L)-dt*v['mean_viscosity'].astype(L)*n-dt*v['mean_heat'].astype(L);scale=np.max(data['energy'].astype(L)+dt*v['production'].astype(L)+np.maximum(flow,0));bank=float(np.max(abs(balance))/scale);check(bank<=crit['bank_relative_eps']*np.finfo(float).eps,'native integrated original energy bank')
  work=L(s['rho_0'])*dt*np.sum(k[:,:3].astype(L)*v['nmid'][:,:3].astype(L)*current['volume'][:,:3].astype(L));independent_work=L(physical_summary['mixing_work_J']);frozen_work=reference['FD'][index-1]['mixing_work_J'] if index else SPEC['baseline_work_J'];check(abs(work-independent_work)<=.01 and abs(work-L(frozen_work))<=.01,'original independent and frozen work .01Jbudget');coefficient=read(point['coefficient'])['coefficient'] if index else baseline['coefficient'];check(np.allclose(k,coefficient,rtol=1e-11,atol=1e-16),'native solved coefficients frozen reference parity');row.update(physical=physical_summary,root_residual=error,native_bank_relative_error=bank,reference_maximum_absolute_errors=errors,mixing_work_J=float(work),independent_work_difference_J=float(work-independent_work),frozen_work_difference_J=float(work-L(frozen_work)));save()
 check(report['local_roots']==5,'frozen five native coupled roots');report.update(status='measured',stage='complete',native_coupled_primals_verified=True,finite_effect_J=report['cases'][2]['mixing_work_J']-report['cases'][0]['mixing_work_J'],scope='Device-native capped conditional rates/CN/transport with host fixed-point orchestration,64-cell symmetric reduction and five original circulation points. Independent RK45 physical/root/bank/PE/inventory/global/source verification; no native full-ocean state or root derivative claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_conditional_calls','local_roots','finite_effect_J','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
