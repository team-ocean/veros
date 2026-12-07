"""Native lagged-source Prandtl branches at a verified column endpoint."""
from pathlib import Path
import ast,hashlib,json,time,traceback,types,zipfile,sys
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
from eos5_prandtl_affine_v1 import coefficients,thresholds
B=Path(__file__).resolve().parent;SP=B/'eos5-prandtl-affine-check-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-prandtl-affine-check-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',checks=[],native_model_steps=0,ODE_integrations=0,roots=0,AD_calls=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
try:
 checked(SPEC['producer']);checked(SPEC['helper']);accepted=load(SPEC['accepted_result']);check(accepted['actual_friction_feedback_column_verified'],'accepted actualpositiveenergy root');hist=load(SPEC['historical_parent']);s=hist['response_settings'];archive=checked(SPEC['archived_sources'])
 with zipfile.ZipFile(archive) as z:text=z.read('veros/core/tke.py').decode();check(hashlib.sha256(text.encode()).hexdigest()==hist['provenance']['source_sha256']['veros/core/tke.py'],'frozen nativeconstitutivebody')
 with np.load(checked(accepted['accepted_root']),allow_pickle=False) as z:v={n:z[n] for n in z.files}
 with np.load(checked(accepted['selected_column']['profiles']),allow_pickle=False) as z:a={n:z[n] for n in z.files}
 kb=int(a['kbot'])-1;old=int(a['taum1']);energy=np.asarray(v['end'],dtype=float);N=np.asarray(v['Nnew'],dtype=float);previous=np.asarray(v['M']*v['mean_mu'],dtype=float);h=a['dzt'];n=len(h);check(kb==1 and np.all(energy>=0) and np.all(N>0) and np.all(previous>=0),'exact acceptedpositiveendpoint andgeneratedfrictionsource')
 class At:
  def __getitem__(self,index):return index
 def update(array,index,value):out=array.copy();out[index]=value;return out
 def for_loop(begin,end,body,value):
  for j in range(begin,end):value=body(j,value)
  return value
 node=next(x for x in ast.parse(text).body if isinstance(x,ast.FunctionDef) and x.name=='set_tke_diffusivities_kernel');node.decorator_list=[];namespace=dict(npx=np,safe_sqrt=np.sqrt,allocate=lambda dims,names:np.zeros((1,1,n)),update=update,at=At(),for_loop=for_loop,utilities=types.SimpleNamespace(enforce_boundaries=lambda value,cyclic:value),KernelOutput=lambda **kw:kw);exec(compile(ast.Module(body=[node],type_ignores=[]),'archived-tke','exec'),namespace)
 def native(source):
  fullE=np.r_[0.,energy];fullN=np.r_[0.,N];mask=np.r_[0.,np.ones(len(energy))];vars=types.SimpleNamespace(tke=fullE[None,None,:,None],Nsqr=fullN[None,None,:,None],tau=0,maskW=mask[None,None,:],dzt=a['dzt'],dzw=a['dzw'],zw=a['zw'],K_diss_v=np.r_[0.,source][None,None,:],kappaM=np.zeros((1,1,n)),kappaH=np.zeros((1,1,n)),Prandtlnumber=np.zeros((1,1,n)));state=types.SimpleNamespace(variables=vars,settings=types.SimpleNamespace(**s),dimensions=dict(xt=1,yt=1,zt=n));return {name:np.asarray(value)[0,0,kb:] for name,value in namespace['set_tke_diffusivities_kernel'](state).items()}

 endpoint=energy.copy();profile=np.maximum(s['kappaH_min'],(.8+1.05/s['pi']*np.arctan((-a['zw'][kb:]-2500.)/222.2))*1e-4);profile[-1]=0;fraction=float(accepted['background_fraction']);breaks=thresholds(N,previous,profile,s);cases=[('endpoint',energy.copy()),('initial-energy-range',a['tke'][kb:,old].copy())]
 for j,values in enumerate(breaks):
  for bi,value in enumerate(values):
   for side in (1-1e-6,1.,1+1e-6):
    trial=endpoint.copy();trial[j]=float(value*side);free=np.sqrt(2*trial/N)
    if np.all(free>s['mxl_min']) and np.max(free)<np.min(h[kb:]) and np.max(s['c_k']*np.sqrt(2/N)*trial)<s['kappaM_max']:cases.append(('node-'+str(j)+'-boundary-'+str(bi)+'-side-'+str(side),trial))
 errors=[];endpoint_new=None
 for label,trial in cases:
  energy=trial;actual=native(previous);raw=np.minimum(s['kappaM_max'],s['c_k']*actual['mxl']*np.sqrt(energy));ms,mc,ks,kc,Pr=coefficients(energy,N,previous,profile,fraction,s);pred_mu=ms*energy+mc;pred_heat=ks*energy+kc;expected_heat=raw/actual['Prandtlnumber']+fraction*np.maximum(profile-raw/actual['Prandtlnumber'],0);expected_heat[-1]=0;unit_pass=np.allclose(pred_mu,actual['kappaM'],rtol=1e-12,atol=1e-11) and np.allclose(Pr,actual['Prandtlnumber'],rtol=1e-12,atol=1e-11) and np.allclose(pred_heat,expected_heat,rtol=1e-12,atol=1e-11);check(unit_pass,'native coefficient branches '+label);ms1,mc1,ks1,kc1,_=coefficients(energy,N,previous,profile,1.,s);check(np.allclose((ks1*energy+kc1)[:-1],actual['kappaH'][:-1],rtol=1e-12,atol=1e-11),'fullnativefloor branch '+label);errors.append(float(np.max(abs(pred_heat-expected_heat))))
  if label=='endpoint':endpoint_new=np.array(pred_heat,dtype=float)
 energy=endpoint;zero=native(np.zeros_like(previous));raw0=s['c_k']*zero['mxl']*np.sqrt(energy);baseline=raw0/10+fraction*np.maximum(profile-raw0/10,0);baseline[-1]=0;ratio=np.divide(endpoint_new[:-1],baseline[:-1],out=np.ones(len(energy)-1),where=baseline[:-1]>0);path=OUT/'coefficient-branches.npz';np.savez_compressed(path,energy=endpoint,N=N,previous_source=previous,profile=profile,limited_heat_updated=endpoint_new,limited_heat_zero=baseline,Pr_thresholds=np.array([len(x) for x in breaks]));report.update(status='verified',native_Prandtl_affine_branches_verified=True,native_component_evaluations=len(cases)+1,boundary_cases=len(cases),maximum_heat_coefficient_error=max(errors),maximum_endpoint_limited_heat_ratio=float(np.max(ratio)),endpoint_limited_heat_relative_changes=(ratio-1).tolist(),fields=ref(path),scope='Constitutive algebra against exactarchivednativebody at unchangedactualendpoint/range and namedpositivebranchboundaries. TruePr1/intermediate/Pr10includingnativeepsilon andlimitedheatfloor. No newtrajectory/root/ODE/AD,timeaccuracy ornativeglobaladoption. The affineformula is restricted to certifiedfreebuoyancylength/uncappedviscosity;eventintegrator stillneeds generalhistory support.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','native_Prandtl_affine_branches_verified','boundary_cases','maximum_heat_coefficient_error','maximum_endpoint_limited_heat_ratio','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
