"""Saved tangent verification after repairing independent complex-flux arithmetic."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
from pathlib import Path
import ast,json,hashlib,time,traceback
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'native-symmetric-full-jvp-saved-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-symmetric-full-jvp-saved-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],native_evaluations=0,AD_calls=0,reference_ODE_integrations=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(okay,name):report['checks'].append(dict(name=name,passed=bool(okay)));save();assert bool(okay),name
try:
 checked(SPEC['producer'])
 for item in SPEC['sources']:checked(item)
 raw=json.loads(checked(SPEC['captured_native_JVP']).read_text());baseline=json.loads(checked(SPEC['native_primal']).read_text());old=read(raw['initial']);value=read(raw['primal']);fields=read(raw['carry_tangent']);seed=read(raw['initial_tangent']);s=baseline['settings'];du,dw=seed['u'],seed['w'];data=dict(width=old['dzw'].copy());data['width'][-1]/=2;reference_endpoint=read(baseline['endpoint']);check(raw['status']=='failed' and not raw['nonfinite'] and 'independent complex tracer direction premix temp' in raw['error'],'retained failure is postcapture independent checker, not a nonfinite native derivative');check(len(old)==176 and len(fields)==164 and all(np.isfinite(v).all() for v in fields.values()),'complete finite captured native tangent')
 for name,actual in value.items():
  expected=reference_endpoint[name]
  if name=='research_capped_trace':
   report['strict_error_trace_parity_passed']=bool(np.allclose(actual,expected,rtol=1e-12,atol=1e-11));report['error_trace_maximum_difference']=float(np.max(abs(actual[:,2]-expected[:,2])));check(all(np.array_equal(actual[:,i],expected[:,i]) for i in (0,1,3,4,5)),'unchanged physical adaptive path');continue
  moment=name in ('tke','tke_diss','research_capped_mean_energy','research_capped_mean_kappa','research_capped_mean_heat');rtol,atol=(1e-11,1e-16) if moment else (1e-12,1e-11);check(np.allclose(actual,expected,rtol=rtol,atol=atol),'original physical primal parity '+name)
 from symmetric_saved_reference_v1 import half as old_half
 from symmetric_saved_reference_v2 import half as new_half
 ti=int(old['tau']);previous,_=old_half(old,s,old['temp'][...,ti],old['salt'][...,ti]);repaired,_=new_half(old,s,old['temp'][...,ti],old['salt'][...,ti]);check(all(np.array_equal(previous[n],repaired[n]) for n in previous),'complex dtype correction preserves ordinary pretransport bitwise')
 r=(slice(2,-2),slice(2,-2));t=int(value['tau'])
 # The new tracer map is polynomial transport plus a linear CN solve at the supplied coefficient tangent.
 # Complex arithmetic checks this chain independently of JAX; complete control FD remains separate.
 from symmetric_saved_reference_v2 import half
 p=checked(SPEC['cn_helper']);node=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='cn');exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),globals())
 complex_step=1e-20;ca={n:v.astype(complex) if np.issubdtype(v.dtype,np.floating) else v.copy() for n,v in old.items()};ca['u']+=1j*complex_step*np.asarray(du);ca['w']+=1j*complex_step*np.asarray(dw);ti=int(old['tau']);pre,_=half(ca,s,ca['temp'][...,ti],ca['salt'][...,ti]);ck=value['kappaM'][r].astype(complex)+1j*complex_step*fields['kappaM'][r];total=ck+np.r_[np.full(3,2e-5),0.];mixed={n:pre[n].copy() for n in ('temp','salt')};mixed['temp'][r]=cn(pre['temp'][r],total,old['dzt'],old['dzw'],s['dt_mom'],old['forc_temp_surface'][r]);offset=pre['salt'][r][...,:1];mixed['salt'][r]=cn(pre['salt'][r]-offset,total,old['dzt'],old['dzw'],s['dt_mom'],old['forc_salt_surface'][r])+offset
 for n in mixed:mixed[n][:2]=mixed[n][-4:-2];mixed[n][-2:]=mixed[n][2:4]
 final_ref,_=half(ca,s,mixed['temp'],mixed['salt']);groups={}
 for stage,expected in [('premix',pre),('postmix',mixed),('endpoint',final_ref)]:
  for n in ('temp','salt'):
   field=('research_capped_'+stage+'_'+n) if stage!='endpoint' else n;actual=fields[field][r];actual=actual[...,t] if stage=='endpoint' else actual;direction=expected[n][r].imag/complex_step;bound=SPEC['criteria']['FD_absolute']+SPEC['criteria']['FD_relative']*np.linalg.norm(direction);ratio=float(np.linalg.norm(actual-direction)/bound);groups[stage+'_'+n]=ratio;report['independent_tracer_chain_error_to_tolerance']=groups;save();check(ratio<=1,'independent complex tracer direction '+stage+' '+n)
 dt=L(s['dt_mom']);rho=L(s['rho_0']);volume=actual_volume=value['area_t'][r][...,None].astype(L)*np.asarray(data['width'],dtype=L);k=value['kappaM'][r].astype(L);dk=fields['kappaM'][r].astype(L);n=value['research_capped_nmid'][r].astype(L).copy();dn=fields['research_capped_nmid'][r].astype(L).copy();n[...,-1]=0;dn[...,-1]=0;work_derivative=rho*dt*np.sum((dk*n+k*dn)*volume);report['physical_work_derivative_J']=float(work_derivative);save()
 target=fields['research_capped_mean_kappa'][r];linear_residual=float(np.max(abs(dk-target))/max(1e-30,np.max(abs(dk))));report['implicit_tangent_residual']=linear_residual;save();check(linear_residual<=SPEC['linear_relative_tolerance'],'actual native implicit tangent residual');q=value['research_capped_transport'].astype(L);dq=fields['research_capped_transport'].astype(L);mean=value['research_capped_mean_energy'][r].astype(L);dmean=fields['research_capped_mean_energy'][r].astype(L);flow=(dt*(q@dmean.ravel()+dq@mean.ravel())).reshape(k.shape);terms=[rho*dt*np.sum(fields['K_diss_v'][r].astype(L)*volume),rho*np.sum(flow*volume),-rho*np.sum(fields['tke'][r][...,t].astype(L)*volume),-work_derivative,-rho*dt*np.sum(fields['research_capped_mean_heat'][r].astype(L)*volume)];closure=sum(terms);bound=500*L(np.finfo(float).eps)*(sum(abs(v) for v in terms)+1);report.update(directional_energy_residual_J=float(closure),directional_energy_bound_J=float(bound));save();check(abs(closure)<=bound,'original differentiated physical source/transport/work/heat balance');check(value['research_capped_RK_status']==0 and value['research_capped_root_residual']<=1e-13 and value['research_capped_minimum_stage_energy']>=0,'original primal root/RK/positivity status')
 report.update(status='verified',stage='complete',symmetric_native_JVP_staged_checks_verified=True,scope='Saved176-field primal and164floating tangents only; no new native/AD/energy integration. Corrected independent complex flux checks all six tracer stages, actual implicit tangent residual and directional energy identity. Full-control finite differences/Taylor/useful prediction and complete reverse/replay remain unverified. Normalized RK error diagnostic accuracy remains unsupported; original failed checker retained.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','physical_work_derivative_J','implicit_tangent_residual','directional_energy_residual_J','directional_energy_bound_J','independent_tracer_chain_error_to_tolerance','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
