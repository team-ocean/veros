"""Native lagged-source Prandtl branches at a verified column endpoint."""
from pathlib import Path
import ast,hashlib,json,time,traceback,types,zipfile,sys
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
B=Path(__file__).resolve().parent;SP=B/'eos5-prandtl-history-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-prandtl-history-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',checks=[],native_model_steps=0,ODE_integrations=0,roots=0,AD_calls=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
try:
 checked(SPEC['producer']);accepted=load(SPEC['accepted_result']);check(accepted['actual_friction_feedback_column_verified'],'accepted actualpositiveenergy root');hist=load(SPEC['historical_parent']);s=hist['response_settings'];archive=checked(SPEC['archived_sources'])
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
 new=native(previous);zero=native(np.zeros_like(previous));raw=np.minimum(s['kappaM_max'],s['c_k']*new['mxl']*np.sqrt(energy));mp.mp.dps=80;reference=[]
 for nn,rr,ss in zip(N,raw,previous):
  Ri=mp.mpf(float(nn))/max(mp.mpf(float(ss))/max(mp.mpf('1e-12'),mp.mpf(float(rr))),mp.mpf('1e-12'));reference.append(float(max(1,min(10,mp.mpf('6.6')*Ri))))
 check(np.allclose(new['Prandtlnumber'],reference,rtol=1e-12,atol=1e-11),'independent80digit nativeRiPr reconstruction');profile=np.maximum(s['kappaH_min'],(.8+1.05/s['pi']*np.arctan((-a['zw'][kb:]-2500.)/222.2))*1e-4);expected=np.maximum(profile,raw/np.asarray(reference));check(np.allclose(new['kappaH'],expected,rtol=1e-12,atol=1e-11),'independent nativeheatfloor/profile ownership withupdatedhistory');aa=s['c_k']*np.sqrt(2/N);emin=energy;emax=np.asarray(a['tke'][kb:,old],dtype=float);check(np.all(emax>=emin) and np.max(np.sqrt(2*emax/N))<np.min(h[kb:]) and np.all(np.sqrt(2*emin/N)>s['mxl_min']) and np.max(aa*emax)<s['kappaM_max'],'captured energy rangefreeoflength/capbranches');E1=np.divide(previous,6.6*N*aa,out=np.zeros_like(previous),where=previous>0);E10=10*E1;branches=[]
 for j in range(len(energy)):
  present=[]
  if previous[j]==0:present=['Pr10']
  else:
   if emin[j]<=E1[j]:present.append('Pr1')
   if emax[j]>=E1[j] and emin[j]<=E10[j]:present.append('intermediate')
   if emax[j]>=E10[j]:present.append('Pr10')
  branches.append(present)
 cp=OUT/'history-branches.npz';np.savez_compressed(cp,energy_endpoint=energy,energy_initial=emax,N_endpoint=N,previous_source=previous,raw_viscosity=raw,native_Pr_updated=new['Prandtlnumber'],native_Pr_zero=zero['Prandtlnumber'],native_kappaH_updated=new['kappaH'],native_kappaH_zero=zero['kappaH'],Pr1_threshold=E1,Pr10_threshold=E10,turbulent_middle_coefficient=np.divide(previous,6.6*N));report.update(status='verified',native_generated_source_Prandtl_branches_verified=True,endpoint_Pr10_nodes=int(np.sum(np.isclose(new['Prandtlnumber'],10,rtol=1e-12,atol=1e-11))),endpoint_intermediate_nodes=int(np.sum((new['Prandtlnumber']>1)&(new['Prandtlnumber']<10))),endpoint_Pr1_nodes=int(np.sum(new['Prandtlnumber']==1)),endpoint_Pr_minimum=float(np.min(new['Prandtlnumber'])),endpoint_Pr_maximum=float(np.max(new['Prandtlnumber'])),maximum_updated_to_zero_history_heatdiffusivity_ratio=float(np.max(new['kappaH']/zero['kappaH'])),Pr10_only_entire_captured_range=all(x==['Pr10'] for x in branches),range_branches=branches,fields=ref(cp),accepted_root=accepted['accepted_root'],source_phase='Generated priorK_diss_v=M*meanphysicalviscosity fromacceptedstep;endpointTKE/Nnew usedwithout reset. Nativekernel isexecuted as1Dconstitutivebody;horizontalboundaryidentity isvalidonlyfor this closure calculation.',scope='Savedstate source-history/coefficienteligibility,zero newtrajectory/root/ODE/AD. No time-refinement or nativeglobalmodelclaim. IntermediatePr makes turbulentthermalcoefficient constant(previoussource/(6.6N))while rawviscosity islinear inE;Pr1/Pr10 branches arelinear. Same native law canbe represented by additional exactevents,notbykeepingPr10frozen.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','native_generated_source_Prandtl_branches_verified','endpoint_Pr10_nodes','endpoint_intermediate_nodes','endpoint_Pr1_nodes','endpoint_Pr_minimum','Pr10_only_entire_captured_range','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
