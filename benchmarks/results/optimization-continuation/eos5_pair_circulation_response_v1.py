"""Carried implicit mixing response and native reverse through two half steps."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time as clock,traceback,sys,ast
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'eos5-pair-circulation-response-v1-specification.json';SPEC=json.loads(SP.read_text());sys.path.insert(0,SPEC['worktree']);sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps');p=Path(SPEC['configuration']['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==SPEC['configuration']['sha256'];fn=next(x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='configure');exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),globals());configure('cpu')
import mpmath as mp
mp.mp.dps=80
import jax
import jax.numpy as jnp
from eos5_jax_pair_circulation_v1 import quantities,KEYS
from eos5_circulation_source_variation_v1 import source_variation
OUT=B/'eos5-pair-circulation-response-v1-cpu';OUT.mkdir(exist_ok=False);START=clock.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],halves=[],native_JVP_products=0,native_VJP_calls=0,MP_augmented_exponentials=0,new_roots=0,new_pressure_integrals=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=clock.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def snapshot(name,values):p=OUT/(name+'.npz');np.savez_compressed(p,**values);return ref(p)
def host_tree(values):return {k:np.asarray(v).copy() for k,v in values.items()}
try:
 checked(SPEC['producer'])
 for v in SPEC['sources']:checked(v)
 candidate=load(SPEC['physical_candidate']);history=load(SPEC['native_history']);coarse=load(SPEC['coarse_response']);check(candidate['native_physical_floor_history_candidate_verified'] and history['native_history_admission_passed'] and coarse['coarse_local_circulation_response_verified'],'physicalandlocalprerequisites')
 accepted=[history['halves'][0],candidate];known=[arrays(accepted[0]['accepted']),arrays(candidate['primal'])];host1=arrays(accepted[0]['inputs']);host1.update(mu=known[0]['input_mu'],kh=known[0]['input_kh']);host2=arrays(candidate['inputs']);weights=arrays(candidate['weights'])['weights'];n=len(host1['h']);size=n-1;names=tuple(host1);check(tuple(host2)==names,'sameargumentordering');q0=jnp.zeros(size,dtype=jnp.float64);zero=jnp.asarray(0.,dtype=q0.dtype);W=jnp.asarray(weights);stages=[]
 for mode,host in enumerate((host1,host2),1):
  entry=dict(mode=mode,basis=[]);report['halves'].append(entry);report['stage']='half-'+str(mode)+'-forward';save()
  if mode==2:
   previous=stages[0];base1=previous['base'];host.update(high=base1['cn_high'],low=base1['cn_low'],energy=base1['end'],previous=base1['source_history'])
   seed={k:np.zeros_like(v) for k,v in host.items()}
   for key,field in [('high','cn_high'),('low','cn_low'),('energy','end'),('previous','source_history')]:seed[key]=previous['implicit'][field]
  else:
   seed={k:np.zeros_like(v) for k,v in host.items()};seed['high'][2:]=host['high'][2:];seed['low'][2:]=host['low'][2:]
  entry['inputs']=snapshot('half-'+str(mode)+'-inputs',host);entry['incoming_tangent']=snapshot('half-'+str(mode)+'-incoming-tangent',seed);args=tuple(jnp.asarray(host[k]) for k in names);argseed=tuple(jnp.asarray(seed[k]) for k in names);zeros=tuple(jnp.zeros_like(x) for x in args)
  def product(q,a,qs,ts):return jax.jvp(lambda x,y:quantities(mode,x,y,W),(q,a),(qs,ts),has_aux=True)
  compiled=jax.jit(product).lower(q0,args,q0,zeros).compile();columns=[];base=None
  for j in range(size+1):
   qs=jnp.asarray(np.eye(size)[j]) if j<size else q0;ts=zeros if j<size else argseed;primal,tangent,aux=compiled(q0,args,qs,ts);jax.block_until_ready((primal,tangent,aux));primal,tangent,aux=host_tree(primal),host_tree(tangent),host_tree(aux);report['native_JVP_products']+=1
   if base is None:
    base=primal;entry['primal']=snapshot('half-'+str(mode)+'-primal',base);entry['domain']=snapshot('half-'+str(mode)+'-domain',aux);check(int(aux['status'])==0 and np.max(abs(base['residual']))<=1e-13,'acceptednativehalfroot '+str(mode));check(all(np.array_equal(base[k],known[mode-1][k]) for k in ('cn_high','cn_low','cn_delta','input_mu','input_kh')),'exactphysicalCNlineage '+str(mode));entry['prepared_maximum_changes']={k:float(np.max(abs(base[k]-known[mode-1][k]))) for k in ('N','M','Q')};check(all(np.array_equal(base[k],known[mode-1][k]) for k in ('N','M','Q')),'samephysicalpreparedcoefficients '+str(mode))
   else:check(all(np.array_equal(primal[k],base[k]) for k in base),'immutableprimal '+str(mode)+'/'+str(j))
   check(np.all(tangent['mean_mu']==0),'strictfloorzeroresponse '+str(mode)+'/'+str(j))
   if j<size:columns.append(tangent);entry['basis'].append(snapshot('half-'+str(mode)+'-basis-'+str(j).zfill(2),tangent))
   else:partial=tangent;entry['incoming_partial']=snapshot('half-'+str(mode)+'-incoming-partial',partial)
  matrices={k:np.stack([c[k] for c in columns],axis=-1) for k in base};J=matrices['residual'];qalpha=np.linalg.solve(J,-partial['residual']);implicit={k:partial[k]+np.tensordot(matrices[k],qalpha,axes=([-1],[0])) for k in base};condition=float(np.linalg.cond(J,np.inf));gamma=size*np.finfo(float).eps/(1-size*np.finfo(float).eps);back=np.max(abs(J@qalpha+partial['residual']))/(np.linalg.norm(J,np.inf)*np.linalg.norm(qalpha,np.inf)+np.linalg.norm(partial['residual'],np.inf));correction=abs(np.sum(matrices['work'].astype(L)*np.linalg.solve(J,-base['residual']).astype(L)));entry.update(condition_inf=condition,conditioning_roundoff_estimate=condition*gamma,linear_backward_error=float(back),inverse_residual_work_estimate_J=float(correction),solved_work_tangent_J=float(implicit['work']),Jacobian_fields=snapshot('half-'+str(mode)+'-Jacobian-fields',matrices),implicit_solution=snapshot('half-'+str(mode)+'-implicit-solution',dict(J=J,qalpha=qalpha)),implicit_fields=snapshot('half-'+str(mode)+'-implicit-fields',implicit));check(np.isfinite(condition) and condition*gamma<.002 and back<=1e-13 and correction<=L('.01') and np.max(abs(implicit['residual']))<=1e-13,'implicitaccuracy '+str(mode))
  dt=L(host['dt_mom']);tr=L(host['dt_tracer']);dQmean=np.asarray(implicit['Q'],dtype=L)@base['mean'].astype(L)+base['Q'].astype(L)@implicit['mean'].astype(L);terms=[implicit['end'].astype(L),-seed['energy'].astype(L),-dt*dQmean,-dt*(implicit['M'].astype(L)*base['mean_mu'].astype(L)+base['M'].astype(L)*implicit['mean_mu'].astype(L)),tr*(implicit['input_kh'].astype(L)*base['N'].astype(L)+base['input_kh'].astype(L)*implicit['N'].astype(L)),dt*implicit['heat'].astype(L)];defect=sum(terms);allowance=500*np.finfo(float).eps*sum(abs(x) for x in terms);entry.update(linearized_bank_maximum_error=float(np.max(abs(defect))),linearized_bank_minimum_margin=float(np.min(allowance-abs(defect))),source_history_tangent_norm=float(np.max(abs(implicit['source_history']))));check(np.all(abs(defect)<=allowance),'originallinearizedenergybank '+str(mode));stages.append(dict(base=base,implicit=implicit,partial=partial,matrices=matrices,J=J,args=args,argseed=argseed,host=host));save()
  if mode==1:
   report['stage']='first-half-independent-source-variation';save();source_variation(base,partial,host,weights,report,check,lambda name,values:snapshot('half-1-'+name,values),save)
 report['stage']='native-reverse-carried-implicit-objective';save();scale=1e12;carrykeys=('cn_high','cn_low','end','source_history');cot={k:jnp.zeros_like(jnp.asarray(stages[0]['base'][k])) for k in carrykeys};reference={k:jnp.asarray(stages[0]['base'][k]) for k in carrykeys}
 for mode in (2,1):
  stage=stages[mode-1];entry=report['halves'][mode-1];args=stage['args'];localcot=cot
  def objective(q,a,lam):
   out,_=quantities(mode,q,a,W,reverse=True);value=out['work']/scale-jnp.vdot(lam,out['residual'])
   if mode==1:
    for k in carrykeys:value=value+jnp.vdot(localcot[k],out[k]-reference[k])
   return value,tuple(out[k] for k in KEYS)
  def reverse(q,a,lam):
   value,pull,moments=jax.vjp(lambda x,y:objective(x,y,lam),q,a,has_aux=True);gq,ga=pull(jnp.asarray(1.,dtype=q.dtype));return value,moments,gq,ga
  compiled=jax.jit(reverse).lower(q0,args,q0).compile();value,moments,gq,ga=compiled(q0,args,q0);jax.block_until_ready((value,moments,gq,ga));report['native_VJP_calls']+=1;lam=np.linalg.solve(stage['J'].T,np.asarray(gq));value,moments,gq,ga=compiled(q0,args,jnp.asarray(lam));jax.block_until_ready((value,moments,gq,ga));report['native_VJP_calls']+=1;grad={k:np.asarray(v) for k,v in zip(names,ga)};entry.update(adjoint_solution=snapshot('half-'+str(mode)+'-adjoint',dict(lam=lam,q_gradient=np.asarray(gq),**{'arg_'+k:v for k,v in grad.items()})),adjoint_stationarity=float(np.max(abs(np.asarray(gq)))));check(np.all(np.isfinite(np.asarray(gq))) and np.max(abs(np.asarray(gq)))<=1e-13,'nativeadjointimplicitstationarity '+str(mode))
  check(all(np.all(abs(np.asarray(v)-stage['base'][k])<=1e-16+1e-11*abs(stage['base'][k])) for k,v in zip(KEYS,moments)),'reversepreservesphysicalforwardmoments '+str(mode))
  if mode==2:cot={k:jnp.asarray(grad[name]) for k,name in zip(carrykeys,('high','low','energy','previous'))}
  else:reverse_total=scale*sum(np.sum(grad[k].astype(L)*stage['host'][k].astype(L)*np.asarray([0,0,1,1],dtype=L)[:,None]) for k in ('high','low'))
 direct=sum(L(stage['implicit']['work']) for stage in stages);error=abs(direct-reverse_total);report.update(solved_cumulative_work_tangent_J=float(direct),native_reverse_work_tangent_J=float(reverse_total),forward_reverse_error_J=float(error),coarse_work_tangent_J=coarse['solved_work_tangent_J'],relative_time_response_difference=float((direct-L(coarse['solved_work_tangent_J']))/L(coarse['solved_work_tangent_J'])),predicted_original_positive_trial_change_J=float(L('.001')*direct));check(error<=L('.01'),'originalabsolutecompleteforwardreverseprecision');check(report['native_JVP_products']==28 and report['native_VJP_calls']==4 and report['MP_augmented_exponentials']==1,'boundedfullpairwork');report.update(status='verified',stage='complete',pair_circulation_forward_reverse_verified=True,scope='TwohalveswithfullCN/TKE/generatedsourcehistorycarryand13solvedthermalmeansperhalf. InitiallogU/Vcontrolonly,strictfloorviscosityresponsezero. Completeforward/nativeadjointandindependentfirstpartialverified;originalsignedphysicalFD/Taylor/usefulfinitepredictionandtime-responsephysicalscreensremain. Originalnativepolicyfailureunchanged.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','pair_circulation_forward_reverse_verified','solved_cumulative_work_tangent_J','native_reverse_work_tangent_J','forward_reverse_error_J','relative_time_response_difference','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
