"""Complete native energy root adjoints and saved matched-time comparisons."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time,traceback
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
from eos5_jax_conditional_v2 import prepare
from eos5_jax_enthalpy_path_v1 import observers
B=Path(__file__).resolve().parent;SP=B/'eos5-energy-adjoint-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-energy-adjoint-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;names=('finite_enthalpy','flux_enthalpy','conversion','mixing_work');report=dict(status='running',stage='admission',checks=[],native_energy_VJP=0,new_roots=0,new_physical_maps=0,new_MP_integrals=0)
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
 energy=load(SPEC['native_energy']);implicit=load(SPEC['implicit']);time_result=load(SPEC['time_result']);finite=load(SPEC['finite']);check(energy['native_finite_enthalpy_conversion_response_verified'] and implicit['native_local_implicit_response_verified'] and time_result['matched_time_response_screen_passed'],'verifiedenergy/implicit/timeparents');host=arrays(energy['inputs']);weights=jnp.asarray(host.pop('work_weights'));mass=jnp.asarray(host.pop('mass'));rhoarea=jnp.asarray(host.pop('area_rho'));args=tuple(jnp.asarray(host[k]) for k in host);n=len(host['h']);size=2*n-1;q0=jnp.zeros(size,dtype=jnp.float64);b0=jnp.asarray(0.,dtype=q0.dtype);linear=arrays(implicit['implicit_solution']);J,Fbeta,qbeta=(linear[k] for k in ('J','Fbeta','qbeta'));expected=np.array([energy['tangent'][k] for k in names]);primal=np.array([energy['primal'][k] for k in names]);scale=jnp.asarray(1e12,dtype=q0.dtype)
 def observed(q,beta):
  values=list(args);values[2]=args[2]*jnp.exp(q[:n]);values[3]=jnp.concatenate((args[3][:-1]*jnp.exp(q[n:]),jnp.zeros(1,dtype=q.dtype)));values[9]=args[9]*jnp.exp(beta);cn,z,_=prepare(*values);return observers(cn['delta'],values[3],z['N'],values[0],values[1],values[5],values[6],values[13],mass,rhoarea,weights)/scale
 function=jax.jit(lambda cot:jax.vjp(observed,q0,b0)[1](cot));adjoints=[];report['stage']='complete-native-energy-adjoints';save()
 for j,name in enumerate(names):
  q_gradient,beta_gradient=function(jnp.asarray(np.eye(4)[j]));jax.block_until_ready((q_gradient,beta_gradient));report['native_energy_VJP']+=1;gq=np.asarray(q_gradient);gb=np.asarray(beta_gradient);adjoint=np.linalg.solve(J.T,gq);residual=J.T@adjoint-gq;back_error=np.max(abs(residual))/(np.linalg.norm(J.T,np.inf)*np.linalg.norm(adjoint,np.inf)+np.linalg.norm(gq,np.inf));reverse=(L(gb)-np.sum(adjoint.astype(L)*Fbeta.astype(L)))*L(scale);direct=(L(gb)+np.sum(gq.astype(L)*qbeta.astype(L)))*L(scale);reference=L(energy['independent_tangent_reference_J'][name]);bound=L('.01') if j==3 else L(str(SPEC['energy_variation_precision_J']));entry=dict(observer=name,adjoint_backward_error=float(back_error),direct_J=float(direct),reverse_J=float(reverse),reverse_vs_forward_J=float(reverse-L(expected[j])),reverse_vs_independent_J=float(reverse-reference),direct_reverse_error_J=float(direct-reverse),bound_J=float(bound),fields=snapshot(name+'-adjoint',dict(q_gradient=gq,beta_gradient=gb,adjoint=adjoint)));adjoints.append(entry);report['adjoints']=adjoints;save();check(back_error<=1e-13 and max(abs(direct-reverse),abs(reverse-L(expected[j])),abs(reverse-reference))<=bound,'completephysicalenergyadjoint '+name)
 # Existing independently verified fine histories supply the time comparison.
 report['stage']='saved-energy-response-time-screen';save();fine={c['beta']:c['fine_totals_J'] for c in time_result['cases']};coarse={c['beta']:c for c in finite['cases']};base_fine=fine[0.];time_checks=[];alias={'finite_enthalpy':'finite_enthalpy_change_J','conversion':'nonlinear_pressure_conversion_J','mixing_work':'mixing_work_J'}
 # Base coarse observers have separately verified absolute energy precision.
 coarse_base={name:L(energy['primal'][name]) for name in alias}
 for name,key in alias.items():
  budget=L(str(SPEC['response_budgets_J'][name]));allowance=6*L(str(SPEC['PE_recovery_bound_J']))
  for beta in (.001,-.001):
   fine_change=L(fine[beta][key])-L(base_fine[key]);coarse_change=L(coarse[beta][key])-coarse_base[name];shift=fine_change-coarse_change;passed=abs(shift)+allowance<=budget;entry=dict(observer=name,beta=beta,fine_change_J=float(fine_change),coarse_change_J=float(coarse_change),shift_J=float(shift),conservative_allowance_J=float(allowance),budget_J=float(budget),passed=bool(passed));time_checks.append(entry);report['matched_time_energy_responses']=time_checks;save();check(passed,'savedmatchedtimeenergyresponse '+name+' '+str(beta))
 check(report['native_energy_VJP']==4 and report['new_roots']==0 and report['new_MP_integrals']==0,'boundedcompleteadjoints');report.update(status='verified',stage='complete',complete_native_energy_response_verified=True,scope='Complete native energy-observation gradients through CN/EOS/mean inputs,implicitmean-equationadjointsandoriginalsignedphysicalprediction/reverseprecision,plusseparatelyfrozen1%responsematchedtimescreensusingalreadyverifiedphysicalhistories. Sameactualcolumnandoriginalhorizon. No newroots/oracleintegrals,wholeVerosstep/whole-state/fullclimate/globaladoptionclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','complete_native_energy_response_verified','adjoints','matched_time_energy_responses','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
