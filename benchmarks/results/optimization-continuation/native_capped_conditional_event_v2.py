"""Saved64cellprimal verification and native cap-release analytic calibration."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import hashlib,json,time,traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from native_capped_conditional_moments_v1 import integrate
B=Path(__file__).resolve().parent;SP=B/'native-capped-conditional-event-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-capped-conditional-event-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble
report=dict(status='running',checks=[],native_conditional_calls=0,native_ocean_steps=0,AD_calls=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(okay,name):report['checks'].append(dict(name=name,passed=bool(okay)));save();assert bool(okay),name

def trace_checks(value,dt,maximum):
 count=int(value['trials']);trace=value['trace'];check(trace.shape==(maximum,6) and 0<count<=maximum,'fixedboundedRKtrace');used=trace[:count];accepted=used[:,3]==1;check(np.all(used[:,5]==0) and np.all(used[:,4]>=0) and np.all(used[:,1]>0) and np.all(used[:,1]<=dt/32*(1+500*np.finfo(float).eps)),'all attempted native stages/status/stepbounds valid')
 check(np.all(used[accepted,2]<1) and np.all(used[~accepted,2]>=1),'native step acceptance follows frozen error criterion');check(np.sum(accepted)==int(value['accepted']) and np.sum(~accepted)==int(value['rejected']),'native trace counters exact')
 elapsed=L(0)
 for row in used:
  check(abs(L(row[0])-elapsed)<=500*np.finfo(float).eps*max(1,dt),'trace consumes only accepted time')
  if row[3]:elapsed+=L(row[1])
 check(abs(elapsed-L(dt))<=500*np.finfo(float).eps*dt and np.all(trace[count:]==0),'exacthorizonand inactiveboundedtail')
 return used
report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 checked(SPEC['producer']);checked(SPEC['primitive']);parent=json.loads(checked(SPEC['parent']).read_text());parent_spec=json.loads(checked(SPEC['parent_specification']).read_text());checked(parent_spec['producer']);check(parent['status']=='measured' and parent['native_conditional_calls']==1 and parent['AD_calls']==0 and all(q['passed'] for q in parent['checks']),'completed single native forward prerequisite')
 check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean native resource guard');inputs=read(parent['input']);output=read(parent['output']);reference=json.loads(checked(SPEC['reference']).read_text());base=read(reference['baseline']);settings=parent['settings'];dt=float(inputs['dt_seconds']);eps=L(np.finfo(float).eps)
 for name in ('energy','production','transport','nmid','limits'):check(np.array_equal(inputs[name],base[name]),'exact saved conditional input '+name)
 check(int(output['status'])==0 and float(output['time'])==dt and float(output['minimum_stage_energy'])>=0,'native64cellcompletion/positivity');trace_checks(output,dt,SPEC['maximum_RK_trials'])
 for field,target in [('endpoint','end'),('mean_energy','mean'),('mean_viscosity','target'),('mean_heat','heat')]:check(np.allclose(output[field],base[target],rtol=1e-11,atol=1e-16),'independent saved reference moment parity '+field)
 n=inputs['nmid'].astype(L).copy();n[:,-1]=0;flow=(L(dt)*inputs['transport'].astype(L)@output['mean_energy'].astype(L).ravel()).reshape(inputs['energy'].shape);work=L(dt)*output['mean_viscosity'].astype(L)*n;heat=L(dt)*output['mean_heat'].astype(L);defect=inputs['energy'].astype(L)+L(dt)*inputs['production'].astype(L)+flow-output['endpoint'].astype(L)-work-heat;scale=np.max(inputs['energy'].astype(L)+L(dt)*inputs['production'].astype(L)+np.maximum(flow,0));bank=float(np.max(abs(defect))/scale);check(bank<=500*eps,'independent local physical energy identity')
 native=json.loads(checked(SPEC['native_configuration']).read_text())
 with np.load(checked(native['cases'][0]['initial']),allow_pickle=False) as z:geometry={n:z[n] for n in ('dzw','dxt','dyt')}
 width=geometry['dzw'].astype(L).copy();width[-1]/=2;volume=L(2*geometry['dxt'][2]/64)*L(2*geometry['dyt'][2])*width;actual_work=L(settings['rho_0'])*np.sum(work*volume);expected_work=L(settings['rho_0'])*L(dt)*np.sum(base['target'].astype(L)*n*volume);check(abs(actual_work-expected_work)<=L('.01'),'independent .01Jsaved physical-work precision');report['saved64cell_primal_verified']=True;report['saved_work_difference_J']=float(actual_work-expected_work);report['saved_bank_relative_error']=bank
 scalar=json.loads(checked(SPEC['scalar_reference']).read_text());cap=json.loads(checked(SPEC['cap_reference']).read_text());check(scalar['capped_scalar_moments_verified'],'independently analytic/ODEcapped scalar prerequisite');case=scalar['cases'][1];dt=case['dt_seconds'];energy=np.zeros((1,4));energy[0,0]=cap['peak_energy'];production=np.zeros_like(energy);transport=np.zeros((4,4));nmid=np.full_like(energy,2*cap['cap_activation_energy']/cap['geometric_length_limits_m'][0]**2);limits=np.array(cap['geometric_length_limits_m']);parameters=inputs['parameters']
 path=OUT/'event-input.npz';np.savez_compressed(path,energy=energy,production=production,transport=transport,nmid=nmid,limits=limits,parameters=parameters,dt_seconds=np.asarray(dt));report['input']=ref(path);report.update(stage='native-cap-release',native_conditional_calls=1);save();compiled=jax.jit(integrate,static_argnames=('max_trials',));value=compiled(*map(jnp.asarray,[energy,production,transport,nmid,limits,parameters,np.asarray(dt)]),max_trials=SPEC['maximum_RK_trials']);value=jax.tree.map(lambda v:np.asarray(v.block_until_ready()),value);path=OUT/'event-output.npz';np.savez_compressed(path,**value);report['output']=ref(path)
 check(int(value['status'])==0 and float(value['time'])==dt and float(value['minimum_stage_energy'])>=0,'native event interval completed nonnegative');used=trace_checks(value,dt,SPEC['maximum_RK_trials']);check(int(value['rejected'])>0,'cap release exercises adaptive rejection')
 exact=case['exact'];checks={}
 for field,target in [('endpoint','endpoint'),('mean_energy','mean_energy'),('mean_viscosity','mean_viscosity'),('mean_heat',None)]:
  expected=np.zeros((1,4));expected[0,0]=exact[target] if target is not None else exact['heat']/dt;check(np.allclose(value[field],expected,rtol=1e-11,atol=1e-16),'native cap-release analytic moment '+field);checks[field]=float(np.max(abs(value[field]-expected)))
 check(value['endpoint'][0,0]<cap['cap_activation_energy']<energy[0,0],'native path changes from capped to free length');work=L(dt)*value['mean_viscosity'][0,0]*L(nmid[0,0]);heat=L(dt)*value['mean_heat'][0,0];balance=L(energy[0,0])-L(value['endpoint'][0,0])-work-heat;check(abs(balance)<=500*eps*L(energy[0,0]),'original scalar source-free work/heat bank identity')
 report.update(status='measured',stage='complete',cap_release_primal_verified=True,event_moment_absolute_errors=checks,event_bank_defect=float(balance),event_statistics={n:int(value[n]) for n in ('trials','accepted','rejected')},decision='Saved64cellnative moments independently verified; native adaptive cap release reproduces exact scalar energy/viscosity/heat moments. Conditional derivative tests are now separately actionable.',scope='One additional native source-free4nodecalibration, same peak/caps/constitutive parameters and existingthreeintervalhorizon, plus saved64cellprimal verification. Nativeoceansteps0andAD0. No fullmodel,derivative,time/spatial/adoption promotion.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({n:report.get(n) for n in ('status','native_conditional_calls','saved64cell_primal_verified','cap_release_primal_verified','event_statistics','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
