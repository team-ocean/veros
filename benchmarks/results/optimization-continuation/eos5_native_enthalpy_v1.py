"""Native energy observers through a saved physical mean response."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time,traceback,sys,types,platform,zipfile
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
from eos5_jax_enthalpy_path_v1 import observers
from eos5_column_reference_v2 import exact,functions
B=Path(__file__).resolve().parent;SP=B/'eos5-native-enthalpy-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-native-enthalpy-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;names=('finite_enthalpy','flux_enthalpy','conversion','mixing_work');report=dict(status='running',stage='admission',checks=[],native_JVP=0,native_VJP=0,native_primal=0,MP_pressure_integrals=0,MP_density_evaluations=0,new_roots=0,new_physical_maps=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def snapshot(name,values):p=OUT/(name+'.npz');np.savez_compressed(p,**values);return ref(p)
try:
 checked(SPEC['producer'])
 for v in SPEC['sources']:checked(v)
 implicit=load(SPEC['implicit']);finite=load(SPEC['finite']);check(implicit['native_local_implicit_response_verified'] and finite['native_finite_physical_prediction_verified'],'verifiedphysicalmeanresponse');ispec=load(implicit['specification']);native=load(ispec['native_primal']);host=arrays(native['inputs']);base=arrays(implicit['primal']);tangent=arrays(implicit['implicit_fields']);linear=arrays(implicit['implicit_solution']);direction=arrays(load(ispec['native_AD'])['direction']);weights=direction['work_weights'];n=len(host['h']);nspec=load(native['specification']);cn=load(nspec['native_CN']);cnspec=load(cn['specification']);temporal=load(cnspec['temporal_result']);tspec=load(temporal['specification']);historical=load(tspec['historical_parent']);coarse=load(tspec['coarse_result']);profile=arrays(coarse['selected_column']['profiles']);rho=L(host['rho0']);area=L(profile['area_t']);mass=np.asarray(rho*area*host['h'].astype(L),dtype=float);rhoarea=float(rho*area);constants=tuple(jnp.asarray(v) for v in (host['high'],host['low'],host['d'],host['pressure'],host['dt_tracer'],mass,rhoarea,weights));point=tuple(jnp.asarray(v) for v in (base['cn_delta'],host['kh'],base['N']));input_kh_tangent=np.r_[host['kh'][:-1]*linear['qbeta'][n:],0.];seed=tuple(jnp.asarray(v) for v in (tangent['cn_delta'],input_kh_tangent,tangent['N']));report['runtime']=dict(python=platform.python_version(),jax=jax.__version__,numpy=np.__version__,mpmath=mp.__version__,backend=jax.default_backend());report['inputs']=snapshot('inputs',dict(host,work_weights=weights,mass=mass,area_rho=np.asarray(rhoarea)));report['stage']='native-observer-products';save()
 def f(delta,kh,N):return observers(delta,kh,N,*constants)
 product=jax.jit(lambda a,b,c:jax.jvp(f,(a,b,c),seed));value,jvp=product(*point);jax.block_until_ready((value,jvp));value,jvp=np.asarray(value),np.asarray(jvp);report['native_JVP']=1;report['native_primal']=1;report['primal']=dict(zip(names,map(float,value)));report['tangent']=dict(zip(names,map(float,jvp)));report['fields']=snapshot('native-base-and-tangent',dict(value=value,jvp=jvp,delta_tangent=tangent['cn_delta'],kh_tangent=input_kh_tangent,N_tangent=tangent['N']));save()
 pullback=jax.jit(lambda cot:jax.vjp(f,*point)[1](cot));transpose=[]
 for j in range(4):
  gradients=pullback(jnp.asarray(np.eye(4)[j]));jax.block_until_ready(gradients);report['native_VJP']+=1;g=[np.asarray(v) for v in gradients];contraction=sum(np.sum(a.astype(L)*np.asarray(b,dtype=L)) for a,b in zip(g,seed));error=abs(contraction-L(jvp[j]));bound=L('.01') if j==3 else L(str(SPEC['energy_variation_precision_J']));transpose.append(dict(observer=names[j],contraction=float(contraction),error_J=float(error),bound_J=float(bound)));report['transpose']=transpose;save();check(error<=bound,'nativeobservertranspose '+names[j])
 expected=np.array([cn['native_finite_enthalpy_J'],cn['native_finite_enthalpy_J'],0.,float(base['work'])]);expected[2]=expected[0]-expected[3];errors=value-expected;report['independent_base_errors_J']=dict(zip(names,map(float,errors)));save();check(np.max(abs(errors[:3]))<=SPEC['PE_recovery_bound_J'] and abs(errors[3])<=.01,'originalbaseenergyandworkprecision')
 report['stage']='independent-pressure-energy-variation';save();mp.mp.dps=80
 with zipfile.ZipFile(checked(tspec['archived_sources'])) as z:text=z.read('veros/core/density/gsw.py').decode()
 check(hashlib.sha256(text.encode()).hexdigest()==historical['provenance']['source_sha256']['veros/core/density/gsw.py'],'archivedindependentEOS');G=functions(text,types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max));original_rho=G['gsw_rho']
 def counted_rho(S,T,P):
  report['MP_density_evaluations']+=1
  if report['MP_density_evaluations']>40000:raise AssertionError('independent density evaluation cap')
  return original_rho(S,T,P)
 cells=[];dPE=mp.mpf(0)
 for j in range(n):
  T=exact(base['cn_high'][0,j])+exact(base['cn_low'][0,j]);S=exact(base['cn_high'][1,j])+exact(base['cn_low'][1,j]);dT=exact(tangent['cn_high'][0,j])+exact(tangent['cn_low'][0,j]);dS=exact(tangent['cn_high'][1,j])+exact(tangent['cn_low'][1,j]);P=exact(host['pressure'][j])
  def pressure_derivative(z):
   r=G['rho0']+counted_rho(S,T,z);drT=mp.diff(lambda t:counted_rho(S,t,z),T);drS=mp.diff(lambda s:counted_rho(s,T,z),S);return -10000*(drT*dT+drS*dS)/(r*r)
  contribution=mp.quad(pressure_derivative,[0,P])*exact(rho)*exact(area)*exact(host['h'][j]);dPE+=contribution;cells.append(str(contribution));report['MP_pressure_integrals']+=1;save()
 work_ref=exact(implicit['implicit_work_tangent_direct_J']);truth=[dPE,dPE,dPE-work_ref,work_ref];reference_errors=[exact(jvp[j])-truth[j] for j in range(4)];report['independent_tangent_reference_J']=dict(zip(names,map(str,truth)));report['independent_tangent_errors_J']=dict(zip(names,map(float,reference_errors)));report['pressure_variation_cells']=snapshot('80digit-pressure-variation',dict(cell_J=np.asarray(cells)));save();check(max(abs(x) for x in reference_errors[:3])<=mp.mpf(str(SPEC['energy_variation_precision_J'])) and abs(reference_errors[3])<=mp.mpf('.01'),'independentenergyvariationandoriginalworkprecision')
 # The independently verified physical energy variation closes with explicit conversion.
 bank_weight=rho*area*host['width'].astype(L);new_velocity=base['cn_high'][2:].astype(L)+base['cn_low'][2:].astype(L);velocity_tangent=tangent['cn_high'][2:].astype(L)+tangent['cn_low'][2:].astype(L);dKE=rho*area*np.sum(host['h'].astype(L)*np.sum(new_velocity*velocity_tangent,axis=0));dTKE=np.sum(bank_weight*(tangent['end'].astype(L)-host['energy'].astype(L)+L(host['dt_mom'])*tangent['heat'].astype(L)));global_error=exact(dKE+dTKE)+dPE-exact(jvp[2]);report['independent_linearized_global_energy_error_J']=float(global_error);save();check(abs(global_error)<=mp.mpf(str(SPEC['PE_recovery_bound_J'])),'originalenergyrecoveryonlinearizedphysicalresponse')
 report['stage']='saved-physical-trials';save();compiled=jax.jit(f);cases={};trials=[]
 for c in finite['cases']:
  a=arrays(c['accepted']);result=compiled(jnp.asarray(a['cn_delta']),jnp.asarray(a['input_kh']),jnp.asarray(a['N']));jax.block_until_ready(result);result=np.asarray(result);report['native_primal']+=1;cases[c['beta']]=result;reference=np.array([c['finite_enthalpy_change_J'],c['finite_enthalpy_change_J'],c['nonlinear_pressure_conversion_J'],c['mixing_work_J']]);err=result-reference;trials.append(dict(beta=c['beta'],values_J=dict(zip(names,map(float,result))),independent_errors_J=dict(zip(names,map(float,err)))));report['trials']=trials;save();check(np.max(abs(err[:3]))<=SPEC['PE_recovery_bound_J'] and abs(err[3])<=.01,'originalphysicaltrialenergyandworkprecision '+str(c['beta']))
 comparisons=[];Taylor=[];prediction=[]
 for j,name in enumerate(names):
  for radius in (.001,.0003):
   fd=(L(cases[radius][j])-L(cases[-radius][j]))/(2*L(radius));error=abs(fd-L(jvp[j]));bound=L('1e-8')+L('.002')*abs(L(jvp[j]));comparisons.append(dict(observer=name,radius=radius,error=float(error),bound=float(bound)));report['FD']=comparisons;save();check(error<=bound,'originalphysicalFD '+name+' '+str(radius))
  for sign in (1,-1):
   remainders=[abs(L(cases[sign*radius][j])-L(value[j])-sign*L(radius)*L(jvp[j])) for radius in (.001,.0003)];floor=500*L(np.finfo(float).eps)*max(abs(L(value[j])),*(abs(L(cases[x][j])) for x in cases));resolved=min(remainders)>floor;order=float(np.log(remainders[0]/remainders[1])/np.log(L('.001')/L('.0003'))) if resolved else None;Taylor.append(dict(observer=name,sign=sign,remainders_J=list(map(float,remainders)),roundoff_floor_J=float(floor),resolved=bool(resolved),order=order));report['Taylor']=Taylor;save();check(resolved and order>=1.8,'originalresolvedTaylor '+name+' '+str(sign))
  achieved=L(cases[.001][j])-L(value[j]);predicted=L('.001')*L(jvp[j]);err=abs(achieved-predicted);prediction.append(dict(observer=name,achieved_J=float(achieved),predicted_J=float(predicted),relative_error=float(err/abs(achieved))));report['prediction']=prediction;save();check(err<=L('.1')*abs(achieved),'originalfiniteprediction '+name)
 check(report['native_JVP']==1 and report['native_VJP']==4 and report['native_primal']==5 and report['MP_pressure_integrals']==n and report['MP_density_evaluations']<=40000,'boundedobserverandreferencecalls');report.update(status='verified',stage='complete',native_finite_enthalpy_conversion_response_verified=True,scope='Native residual-form finiteenthalpyandconversion observationchain atone accepted actualcolumn physicalmeanresponse,signedoriginaltrialsandindependentpressurevariation. Existingenergy/work/root/physicalFD/Taylor/predictioncriteriaretained. Newenergyvariationprecisionceilingexplicitlyreusesthe464.8836089478129Jenergyrecoveryceiling. No newroot,physicalmap,fullVerosstep,time/refinement/globalclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_finite_enthalpy_conversion_response_verified','primal','tangent','independent_tangent_errors_J','independent_linearized_global_energy_error_J','prediction','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
