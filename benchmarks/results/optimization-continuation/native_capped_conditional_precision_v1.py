"""Extended-precision reconstruction of the saved conditional Taylor failure."""
from pathlib import Path
import json,hashlib,time,traceback
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'native-capped-conditional-precision-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'native-capped-conditional-precision-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();LD=np.longdouble;NAMES=('endpoint','mean_energy','mean_viscosity','mean_heat');report=dict(status='running',integrations=0,cases=[])
def ref(p):return dict(path=str(p),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):
 with np.load(checked(v),allow_pickle=False) as z:return {k:z[k] for k in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def arrays(label,v):
 p=OUT/(label+'.npz');assert not p.exists();np.savez_compressed(p,**v);return ref(p)
try:
 checked(S['producer']);original=json.loads(checked(S['failed_batch']).read_text());case=original['cases'][0];raw=load(case['input']);direction=load(case['direction']);jvp=load(case['JVP']);coeff=json.loads(checked(S['coefficients']).read_text());a=np.asarray(coeff['A'],dtype=LD);b=np.asarray(coeff['B'],dtype=LD);volume=np.asarray(S['volume_m3'],dtype=LD)[None,:];rho=LD(S['rho']);target=jvp['mean_viscosity'].astype(LD);baseline={};outputs={}
 def integrate(v,steps):
  report['integrations']+=1;assert report['integrations']<=S['budget']['reference_integrations'];energy,p,q,n,limits,params,dt=(v[k] for k in ('energy','production','transport','nmid','limits','parameters','dt_seconds'));shape=energy.shape;count=energy.size;ck,ce,floor,kmax,flag=params;nwork=n.copy();nwork[:,-1]=0;gamma=ce*np.sqrt(n/2);h=dt/steps;y=np.concatenate((energy.ravel(),np.zeros(3*count,dtype=LD)));minimum=np.min(energy)
  def rhs(y):
   e=y[:count].reshape(shape);assert np.min(e)>=0;root=np.sqrt(e);length=np.maximum(floor,np.minimum(np.sqrt(2*e/n),limits));k=np.minimum(kmax,ck*length*root);damp=ce*root/length
   if flag>LD('.5'):damp=np.maximum(damp,gamma)
   heat=damp*e;change=(q@e.ravel()).reshape(shape)+p-k*nwork-heat;return np.concatenate((change.ravel(),e.ravel(),k.ravel(),heat.ravel()))
  for step in range(steps):
   stages=np.zeros((12,4*count),dtype=LD);stages[0]=rhs(y)
   for i in range(1,12):
    candidate=y+h*np.sum(a[i,:,None]*stages,axis=0);minimum=min(minimum,np.min(candidate[:count]));stages[i]=rhs(candidate)
   y=y+h*np.sum(b[:,None]*stages,axis=0);minimum=min(minimum,np.min(y[:count]));assert minimum>=0
  values=tuple(y[i*count:(i+1)*count].reshape(shape)/(dt if i else 1) for i in range(4));assert all(np.isfinite(v).all() for v in values);return dict(zip(NAMES,values)),float(minimum)
 for steps in S['step_counts']:
  for epsilon,sign in [(0.,0)]+[(v,s) for v in S['scales'] for s in (-1,1)]:
   # Form the exact declared linear ray in extended precision. This also resolves input-rounding error in the original float64 driver.
   z=LD(str(epsilon))*sign;current={k:raw[k].astype(LD)+z*direction[k].astype(LD) for k in raw};values,minimum=integrate(current,steps);key=(steps,epsilon,sign);outputs[key]=values
   item=dict(steps=steps,epsilon=epsilon,sign=sign,minimum_stage_energy=minimum,moments=arrays('s'+str(steps)+'-e'+str(epsilon)+'-sign'+str(sign),values));report['cases'].append(item);save()
   if not sign:baseline[steps]=values;continue
   base=baseline[steps];n=raw['nmid'].astype(LD);nd=direction['nmid'].astype(LD);k=base['mean_viscosity'];delta=values['mean_viscosity']-k;workdot=rho*raw['dt_seconds'].astype(LD)*np.sum((target[:,:3]*n[:,:3]+k[:,:3]*nd[:,:3])*volume[:,:3]);remainder=rho*raw['dt_seconds'].astype(LD)*np.sum(((delta-z*target)[:,:3]*n[:,:3]+z*delta[:,:3]*nd[:,:3])*volume[:,:3]);item.update(remainder_J=float(remainder),prediction_J=float(z*workdot),prediction_error_fraction=float(abs(remainder/(z*workdot))));save()
 orders=[]
 for steps in S['step_counts']:
  for sign in (-1,1):
   pair=[next(v for v in report['cases'] if v['steps']==steps and v['epsilon']==e and v['sign']==sign) for e in S['scales']];order=float(np.log(abs(pair[1]['remainder_J']/pair[0]['remainder_J']))/np.log(S['scales'][1]/S['scales'][0]));orders.append(dict(steps=steps,sign=sign,order=order))
 refinement=[]
 for epsilon,sign in [(0.,0)]+[(v,s) for v in S['scales'] for s in (-1,1)]:
  coarse=outputs[(32,epsilon,sign)];fine=outputs[(64,epsilon,sign)];refinement.append(dict(epsilon=epsilon,sign=sign,moment_maximum_difference=[float(np.max(abs(coarse[n]-fine[n]))) for n in NAMES]))
 report.update(status='measured',producer=ref(__file__),specification=ref(SP),longdouble_epsilon=float(np.finfo(LD).eps),Taylor_orders=orders,refinement=refinement,scope='Independent host extended-precision RK arithmetic, exact original conditional linear ray and unchanged signed scales. Fixed-step refinement is a precision diagnostic, not an adaptive native replacement or a cleared native Taylor gate. All initially empty cells are retained with no clipping.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','integrations','seconds','Taylor_orders','error')}))
if report['status']!='measured':raise SystemExit(1)
