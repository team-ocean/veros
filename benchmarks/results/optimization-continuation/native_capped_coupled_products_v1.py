"""Native implicit capped mean-root sensitivity against saved physical trials."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time,traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from native_capped_coupled_map_v1 import conditional
B=Path(__file__).resolve().parent;SP=B/'native-capped-coupled-products-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-capped-coupled-products-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],native_conditional_calls=0,AD_calls=0,native_ocean_steps=0,forward_iterations=[],reverse_iterations=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(okay,name):report['checks'].append(dict(name=name,passed=bool(okay)));save();assert bool(okay),name

def arrays(label,v):
 p=OUT/(label+'.npz');assert not p.exists();np.savez_compressed(p,**v);return ref(p)
def request(stage):report['stage']=stage;report['AD_calls']+=1;report['native_conditional_calls']+=1;check(report['AD_calls']<=SPEC['budget']['AD_calls'],'native derivative budget')
def host(v):return jax.tree.map(lambda a:np.asarray(a.block_until_ready()),v)
try:
 checked(SPEC['producer']);checked(SPEC['map']);checked(SPEC['primitive']);parent=json.loads(checked(SPEC['primal']).read_text());check(parent['status']=='measured' and parent['native_coupled_primals_verified'] and len(parent['cases'])==5,'five physical native coupled roots verified');reference=json.loads(checked(SPEC['reference']).read_text());d=read(reference['reference_derivative']);check(np.max(np.sum(abs(d['moment_coefficient_Jacobian']),axis=1))<SPEC['reference_contraction_bound'],'saved independent root Jacobian predicts bounded solve')
 e=read(parent['environment']);device=jax.tree.map(jnp.asarray,e);k=read(parent['cases'][0]['coefficient'])['coefficient'];root=jnp.asarray(k);zero=jnp.asarray(0.,dtype=root.dtype);rho=parent['settings']['rho_0'];dt=float(e['dt_seconds']);volume=np.broadcast_to(np.asarray([25e9,50e9,50e9,50e9]),k.shape)
 def full(k,control):
  v=conditional(k,control,device);work=rho*device['dt_seconds']*jnp.sum(k[:,:3]*v['nmid'][:,:3]*jnp.asarray(volume[:,:3]));return dict(coefficient=k,endpoint=v['endpoint'],mean_energy=v['mean_energy'],mean_viscosity=v['mean_viscosity'],mean_heat=v['mean_heat'],temp=v['temp'],salt=v['salt'],u=v['u'],production=v['production'],nmid=v['nmid'],transport=v['transport'],work=work)
 def f(k,control):
  v=full(k,control);return v['mean_viscosity'],v['work']
 forward=jax.jit(lambda direction,control_direction:jax.jvp(f,(root,zero),(direction,control_direction)))
 request('partial-control-JVP');primal,partial=host(forward(jnp.zeros_like(root),jnp.asarray(1.)));b=partial[0];z=b.copy();report['partial_control']=arrays('partial-control',dict(coefficient=b,work=partial[1]));report['baseline_primal']=arrays('baseline-primal',dict(coefficient=primal[0],work=primal[1]))
 for iteration in range(SPEC['budget']['maximum_linear_iterations']):
  request('implicit-tangent-iteration');_,product=host(forward(jnp.asarray(z),zero));new=b+product[0];error=float(np.max(abs(new-z))/max(1e-30,np.max(abs(new))));report['forward_iterations'].append(dict(relative_increment=error));z=new;save()
  if error<=SPEC['linear_relative_tolerance']:break
 check(error<=SPEC['linear_relative_tolerance'],'bounded native implicit tangent solve converged');request('implicit-tangent-residual');_,product=host(forward(jnp.asarray(z),zero));residual=float(np.max(abs(z-b-product[0]))/max(1e-30,np.max(abs(z))));check(residual<=SPEC['linear_relative_tolerance'],'native implicit tangent actual residual');report['tangent_residual']=residual
 def reverse(weights,work_seed):
  out,pullback=jax.vjp(f,root,zero);return out,pullback((weights,work_seed))
 reverse=jax.jit(reverse,compiler_options=SPEC['reverse_compiler_options']);request('direct-work-VJP');replay,direct=host(reverse(jnp.zeros_like(root),jnp.asarray(1.)));check(all(np.isfinite(v).all() for v in direct),'finite native direct complete root/control cotangents');check(all(np.allclose(a,b,rtol=1e-11,atol=1e-16) for a,b in zip(replay,primal,strict=True)),'native reverse primal parity');w=direct[0].copy()
 for iteration in range(SPEC['budget']['maximum_linear_iterations']):
  request('implicit-adjoint-iteration');_,cotangents=host(reverse(jnp.asarray(w),jnp.asarray(1.)));check(all(np.isfinite(v).all() for v in cotangents),'finite native combined complete root/control cotangents');new=cotangents[0];error=float(np.max(abs(new-w))/max(1e-30,np.max(abs(new))));report['reverse_iterations'].append(dict(relative_increment=error));w=new;save()
  if error<=SPEC['linear_relative_tolerance']:break
 check(error<=SPEC['linear_relative_tolerance'],'bounded native implicit adjoint solve converged');request('implicit-adjoint-residual');_,cotangents=host(reverse(jnp.asarray(w),jnp.asarray(1.)));reverse_gradient=float(cotangents[1]);adjoint_residual=float(np.max(abs(w-cotangents[0]))/max(1e-30,np.max(abs(w))));check(adjoint_residual<=SPEC['linear_relative_tolerance'],'native implicit adjoint actual residual');report.update(adjoint_residual=adjoint_residual,adjoint=arrays('adjoint',dict(coefficient_adjoint=w,combined_coefficient_cotangent=cotangents[0],control_gradient=cotangents[1],direct_coefficient_cotangent=direct[0],direct_control_cotangent=direct[1])))
 request('total-native-coupled-JVP');fullforward=jax.jit(lambda direction:jax.jvp(full,(root,zero),(direction,jnp.asarray(1.))));value,tangent=host(fullforward(jnp.asarray(z)));report['total_derivative']=arrays('total-derivative',tangent);report['total_primal']=arrays('total-primal',value);gradient=float(tangent['work']);report.update(physical_work_derivative_J=gradient,reverse_gradient_J=reverse_gradient,independent_gradient_J=reference['physical_work_derivative_J']);check(np.isclose(gradient,reverse_gradient,rtol=1e-5,atol=1e-9),'native implicit work forward/reverse contraction');check(np.isclose(gradient,reference['physical_work_derivative_J'],rtol=.002,atol=1e-8),'native implicit work independent gradient')
 mapping=dict(coefficient='coefficient_tangent',endpoint='end',mean_energy='mean',mean_viscosity='target',mean_heat='heat',temp='temp',salt='salt',u='u',production='production',nmid='nmid');ratios={}
 for n,other in mapping.items():
  ratio=float(np.linalg.norm(tangent[n]-d[other])/(1e-8+.002*np.linalg.norm(d[other])));check(ratio<=1,'native total '+n+' independent derivative');ratios[n]=ratio
 report['independent_group_errors_to_tolerance']=ratios;ordinary={};trials=[]
 for row in parent['cases'][1:]:
  v=read(row['output']);v['coefficient']=read(row['coefficient'])['coefficient'];ordinary[(row['epsilon'],row['sign'])]=v;change=L(row['mixing_work_J'])-L(parent['cases'][0]['mixing_work_J']);prediction=L(row['sign'])*L(str(row['epsilon']))*L(gradient);trials.append(dict(epsilon=row['epsilon'],sign=row['sign'],change_J=float(change),prediction_J=float(prediction),remainder_J=float(abs(change-prediction)),prediction_error_fraction=float(abs(change-prediction)/abs(prediction))))
 fd=[]
 for epsilon in SPEC['FD_scales']:
  plus,minus=ordinary[(epsilon,1)],ordinary[(epsilon,-1)];ratios={}
  for n in mapping:
   delta=(plus[n]-minus[n])/(2*epsilon);ratio=float(np.linalg.norm(delta-tangent[n])/(1e-8+.002*np.linalg.norm(tangent[n])));check(ratio<=1,'original native coupled '+n+' grouped differences');ratios[n]=ratio
  work_fd=(L(next(v['mixing_work_J'] for v in parent['cases'] if v['epsilon']==epsilon and v['sign']==1))-L(next(v['mixing_work_J'] for v in parent['cases'] if v['epsilon']==epsilon and v['sign']==-1)))/(2*L(str(epsilon)));ratio=float(abs(work_fd-L(gradient))/(L('1e-8')+L('.002')*abs(L(gradient))));check(ratio<=1,'original native coupled work differences');fd.append(dict(epsilon=epsilon,group_error_to_tolerance=ratios,work_error_to_tolerance=ratio))
 orders=[]
 for sign in (-1,1):
  pair=[next(v for v in trials if v['epsilon']==e and v['sign']==sign) for e in SPEC['FD_scales']];order=float(np.log(pair[1]['remainder_J']/pair[0]['remainder_J'])/np.log(SPEC['FD_scales'][1]/SPEC['FD_scales'][0]));orders.append(dict(sign=sign,order=order,passed=order>=1.8))
 prediction=next(v['prediction_error_fraction'] for v in trials if v['epsilon']==.001 and v['sign']==1);report.update(FD=trials,grouped_FD=fd,Taylor_orders=orders,positive_prediction_error_fraction=prediction);save();check(all(v['passed'] for v in orders) and prediction<=.1,'original native coupled Taylor and useful prediction criteria');report.update(status='measured',stage='complete',native_coupled_circulation_sensitivity_verified=True,scope='One64-cell symmetric capped mean-root circulation derivative,exact native differentiated CN/source/transport/moments,implicit forward/adjoint linear solves checked by actual native residuals and independent full reference Jacobian,ten output groups and work,original five actual native nonlinear roots. Host orchestration and linear iterations; no custom_root/full-state native ocean interface,arbitrary initial empty-energy perturbations,all-observer adjoint/replay/time,long-horizon or physical-adoption claim. Original conditional native Taylor failure remains retained.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({n:report.get(n) for n in ('status','stage','AD_calls','physical_work_derivative_J','reverse_gradient_J','Taylor_orders','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
