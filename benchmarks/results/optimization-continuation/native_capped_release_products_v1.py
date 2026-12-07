"""Native capped moment products against coupled and cap-release reference directions."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import ast,hashlib,json,time,traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from native_capped_conditional_moments_v2 import integrate
B=Path(__file__).resolve().parent;SP=B/'native-capped-release-products-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-capped-release-products-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();NAMES=('endpoint','mean_energy','mean_viscosity','mean_heat');KEYS=('energy','production','transport','nmid','limits','parameters','dt_seconds')
report=dict(status='running',stage='admission',checks=[],native_conditional_calls=0,native_ocean_steps=0,AD_calls=0,cases=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(okay,name):report['checks'].append(dict(name=name,passed=bool(okay)));save();assert bool(okay),name

def arrays(label,values):
 p=OUT/(label+'.npz');assert not p.exists();np.savez_compressed(p,**values);return ref(p)
def request(label,ad=False):
 report['native_conditional_calls']+=1;report['AD_calls']+=int(ad);report['stage']=label;check(report['native_conditional_calls']<=SPEC['budget']['native_conditional_calls'] and report['AD_calls']<=SPEC['budget']['AD_calls'],'frozen component request budget')
def concrete(value):return jax.tree.map(lambda v:np.asarray(v.block_until_ready()),value)
def status(diag,dt):check(diag[0]==0 and diag[1]==dt and 0<diag[2]<=SPEC['maximum_RK_trials'] and diag[3]+diag[4]==diag[2] and diag[5]>=0,'completed positive bounded native product/case')
def work(values,inputs):
 return float(inputs[5][0]*0+1)*float(np.asarray(inputs[6]))*np.sum(values[2][...,:3]*inputs[3][...,:3]*1.)
report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 checked(SPEC['producer']);checked(SPEC['primitive']);transform=json.loads(checked(SPEC['source_change']).read_text());variant=checked(transform['variant']).read_text();edit=transform['changes'][0];check(variant.count(edit['variant'])==1 and variant.replace(edit['variant'],edit['original'])==checked(transform['original']).read_text(),'only representational Boolean ULPguard detached');admission=json.loads(checked(SPEC['event_verification']).read_text());check(admission['saved64cell_primal_verified'] and admission['cap_release_primal_verified'],'independently verified baseline/eventprerequisites')
 first=json.loads(checked(SPEC['baseline_primal']).read_text());reference=json.loads(checked(SPEC['reference']).read_text());b=read(first['input']);d=read(reference['reference_derivative']);native=json.loads(checked(SPEC['native_configuration']).read_text());s=native['settings']
 with np.load(checked(native['cases'][0]['initial']),allow_pickle=False) as z:a={n:z[n] for n in z.files}
 base=read(SPEC['unperturbed_initial']);source=checked(SPEC['fixture_helper']);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'stratification','fixture'}];exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
 source=checked(SPEC['direction_helper']);node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='circulation_direction');exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),globals())
 data=fixture(a,base,64,1.,s);qdot=circulation_direction(data,s)['up'];dk=d['coefficient_tangent'];width=data['width']
 for i in range(64):
  for level in range(3):
   coefficient=s['alpha_tke']*(dk[i,level]+dk[i,level+1])/2/data['h'][level+1];left,right=4*i+level,4*i+level+1;qdot[left,left]-=coefficient/width[level];qdot[left,right]+=coefficient/width[level];qdot[right,right]-=coefficient/width[level+1];qdot[right,left]+=coefficient/width[level+1]
 direction=dict(energy=np.zeros_like(b['energy']),production=d['production'],transport=qdot,nmid=d['nmid'],limits=np.zeros_like(b['limits']),parameters=np.zeros_like(b['parameters']),dt_seconds=np.zeros_like(b['dt_seconds']))
 coupled_target=tuple(d[n] for n in ('end','mean','target','heat'));cases=[dict(label='coupled64',inputs=b,direction=direction,target=coupled_target,baseline=read(first['output']),volume=data['volume'],rho=s['rho_0'],scope='Full reference circulation input direction at fixed coupled root, including source/operator/stratification; nativeouterroot not differentiated.')]
 event=read(admission['input']);event_output=read(admission['output']);scalar=json.loads(checked(SPEC['scalar_reference']).read_text());exact=scalar['cases'][1]['exact'];e0=event['energy'][0,0];n=event['nmid'][0,0];length=event['limits'][0];ck,ce,floor,kmax,_=event['parameters'];dt=float(event['dt_seconds'])
 def rates(e):
  ell=max(floor,min(np.sqrt(2*e/n),length));return ck*ell*np.sqrt(e)*n,ce*e*np.sqrt(e)/ell
 w0,h0=rates(e0);we,he=rates(exact['endpoint']);f0=-w0-h0;fe=-we-he;scalar_values=[e0*fe/f0,e0*(exact['endpoint']-e0)/(f0*dt),e0*(we-w0)/(n*f0*dt),e0*(he-h0)/(f0*dt)];target=[]
 for value in scalar_values:array=np.zeros_like(event['energy']);array[0,0]=value;target.append(array)
 event_direction={key:np.zeros_like(event[key]) for key in KEYS};event_direction['energy'][0,0]=e0;cases.append(dict(label='release',inputs=event,direction=event_direction,target=tuple(target),baseline=event_output,volume=np.ones_like(event['energy']),rho=1.,scope='Source-free peak-energy scale direction, exact autonomous-flow derivative through caprelease. Other initially empty energies remain fixed.'))
 for case in cases[1:]:
  label=case['label'];raw=case['inputs'];inputs=tuple(np.asarray(raw[n]) for n in KEYS);tangents=tuple(case['direction'][n] for n in KEYS);target=case['target'];row=dict(label=label,scope=case['scope'],FD=[]);report['cases'].append(row)
  row['input']=arrays(label+'-input',dict(zip(KEYS,inputs)));row['direction']=arrays(label+'-direction',dict(zip(KEYS,tangents)));row['reference_tangent']=arrays(label+'-reference',dict(zip(NAMES,target)))
  def f(*values):
   value=integrate(*values,max_trials=SPEC['maximum_RK_trials']);diag=jnp.array([value['status'],value['time'],value['trials'],value['accepted'],value['rejected'],value['minimum_stage_energy']],dtype=value['endpoint'].dtype);return tuple(value[n] for n in NAMES),diag
  request(label+'-JVP',ad=True);jvp=jax.jit(lambda *args:jax.jvp(f,tuple(args[:7]),tuple(args[7:])));(primal,diag),(tangent,_) = concrete(jvp(*map(jnp.asarray,inputs+tangents)));status(diag,float(inputs[-1]));check(all(np.allclose(primal[i],case['baseline'][n],rtol=1e-11,atol=1e-16) for i,n in enumerate(NAMES)),'native product original primal parity')
  ratios=[]
  for actual,expected in zip(tangent,target,strict=True):
   error=np.linalg.norm(actual-expected);bound=SPEC['criteria']['FD_absolute']+SPEC['criteria']['FD_relative']*np.linalg.norm(expected);check(error<=bound,'native conditional JVP independent reference');ratios.append(float(error/bound))
  row['JVP']=arrays(label+'-jvp',{**{n:v for n,v in zip(NAMES,tangent)},**{'primal_'+n:v for n,v in zip(NAMES,primal)}});row['reference_error_to_tolerance']=ratios
  size=sum(v.size for v in primal);seed=np.cos(np.arange(size)+.5);seed/=np.linalg.norm(seed);pieces=[];offset=0
  for value in primal:pieces.append(jnp.asarray(seed[offset:offset+value.size].reshape(value.shape)));offset+=value.size
  def reverse(*values):
   output,pullback=jax.vjp(f,*values);return output,pullback((tuple(pieces),jnp.zeros(6,dtype=jnp.float64)))
  request(label+'-VJP',ad=True);reverse=jax.jit(reverse,compiler_options=SPEC['reverse_compiler_options']);(replay,replay_diag),cotangents=concrete(reverse(*map(jnp.asarray,inputs)));status(replay_diag,float(inputs[-1]));check(all(np.isfinite(v).all() for v in cotangents),'finite complete native component input cotangents')
  check(all(np.allclose(actual,expected,rtol=1e-11,atol=1e-16) for actual,expected in zip(replay,primal,strict=True)),'reverse original moment primal parity');left=sum(np.sum(g.astype(np.longdouble)*t.astype(np.longdouble)) for g,t in zip(cotangents,tangents,strict=True));right=np.dot(np.concatenate([v.ravel() for v in tangent]).astype(np.longdouble),seed.astype(np.longdouble));reference_dot=np.dot(np.concatenate([v.ravel() for v in target]).astype(np.longdouble),seed.astype(np.longdouble))
  check(np.isclose(left,right,rtol=SPEC['criteria']['transpose_rtol'],atol=SPEC['criteria']['transpose_atol']) and np.isclose(left,reference_dot,rtol=SPEC['criteria']['FD_relative'],atol=SPEC['criteria']['FD_absolute']),'component forward/reverse/reference contraction');row['VJP']=arrays(label+'-vjp',{**dict(zip(KEYS,cotangents)), 'seed':seed});row['transpose_error']=float(abs(left-right));row['reference_contraction_error']=float(abs(left-reference_dot))
  def physical_work(values,current):return np.longdouble(case['rho'])*np.longdouble(current[-1])*np.sum(values[2][...,:3].astype(np.longdouble)*current[3][...,:3].astype(np.longdouble)*case['volume'][...,:3].astype(np.longdouble))
  baseline_work=physical_work(primal,inputs);work_tangent=np.longdouble(case['rho'])*np.longdouble(inputs[-1])*np.sum((tangent[2][...,:3].astype(np.longdouble)*inputs[3][...,:3].astype(np.longdouble)+primal[2][...,:3].astype(np.longdouble)*tangents[3][...,:3].astype(np.longdouble))*case['volume'][...,:3].astype(np.longdouble));ordinary={};compiled=jax.jit(f)
  for epsilon in SPEC['FD_scales']:
   for sign in (-1,1):
    current=tuple(v+sign*epsilon*t for v,t in zip(inputs,tangents,strict=True));request(label+'-FD-'+str(epsilon)+'-'+str(sign));value,stat=concrete(compiled(*map(jnp.asarray,current)));status(stat,float(inputs[-1]));check(all(np.isfinite(v).all() and np.all(v>=0) for v in value),'finite nonnegative ordinary native moments')
    energy,source,q,nmid,_,_,duration=current;nwork=nmid.astype(np.longdouble).copy();nwork[:,-1]=0;flow=(np.longdouble(duration)*q.astype(np.longdouble)@value[1].astype(np.longdouble).ravel()).reshape(energy.shape);work=np.longdouble(duration)*value[2].astype(np.longdouble)*nwork;heat=np.longdouble(duration)*value[3].astype(np.longdouble);balance=energy.astype(np.longdouble)+np.longdouble(duration)*source.astype(np.longdouble)+flow-value[0].astype(np.longdouble)-work-heat;scale=np.max(energy.astype(np.longdouble)+np.longdouble(duration)*source.astype(np.longdouble)+np.maximum(flow,0));check(np.max(abs(balance))<=500*np.finfo(float).eps*scale,'original ordinary conditional energy bank')
    actual=physical_work(value,current);change=actual-baseline_work;prediction=np.longdouble(sign)*np.longdouble(str(epsilon))*work_tangent;item=dict(epsilon=epsilon,sign=sign,change_J=float(change),prediction_J=float(prediction),remainder_J=float(abs(change-prediction)),prediction_error_fraction=float(abs(change-prediction)/abs(prediction)),moments=arrays(label+'-FD-'+str(epsilon)+'-'+str(sign),dict(zip(NAMES,value))));row['FD'].append(item);ordinary[(epsilon,sign)]=value
  fd=[]
  for epsilon in SPEC['FD_scales']:
   plus,minus=ordinary[(epsilon,1)],ordinary[(epsilon,-1)];ratios=[]
   for p,m,t in zip(plus,minus,tangent,strict=True):
    delta=(p-m)/(2*epsilon);error=np.linalg.norm(delta-t);bound=SPEC['criteria']['FD_absolute']+SPEC['criteria']['FD_relative']*np.linalg.norm(t);check(error<=bound,'original grouped native conditional differences');ratios.append(float(error/bound))
   fd.append(dict(epsilon=epsilon,error_to_tolerance=ratios))
  orders=[]
  for sign in (-1,1):
   pair=[next(q for q in row['FD'] if q['epsilon']==epsilon and q['sign']==sign) for epsilon in SPEC['FD_scales']];order=float(np.log(pair[1]['remainder_J']/pair[0]['remainder_J'])/np.log(SPEC['FD_scales'][1]/SPEC['FD_scales'][0]));orders.append(dict(sign=sign,order=order,passed=order>=SPEC['finite_criteria']['minimum_Taylor_order']))
  admitted=all(v['passed'] for v in orders) and next(v for v in row['FD'] if v['epsilon']==.001 and v['sign']==1)['prediction_error_fraction']<=SPEC['finite_criteria']['maximum_prediction_error_fraction'];row.update(admitted=admitted,grouped_FD=fd,Taylor_orders=orders,work_derivative_J=float(work_tangent));save();check(admitted,'original native conditional Taylor/useful-prediction criteria');jax.clear_caches()
 check(report['native_conditional_calls']==6 and report['AD_calls']==2,'frozen single cap-release case counts');report.update(status='measured',stage='complete',native_conditional_products_verified=True,decision='The analytic source-free cap-release direction passes independent JVP,complete input VJP contraction,original grouped differences,Taylor and finite prediction criteria. Coupled64 native Taylor failure remains preserved; no full native coupled root/ocean claim.',scope='Source-free cap-release peak-energy direction only. Four integrated moment groups, original signed scales. Completecomponentinputcotangents tested only through declared contractions; no arbitraryinitialenergy derivative/fullnativeocean/outerroot/observer/replay/time/adoption promotion.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_conditional_calls','AD_calls','native_conditional_products_verified','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
