"""Finite signed surface-work accounting in an isolated nonlinear column."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
from pathlib import Path
import ast,hashlib,json,time,traceback
from decimal import Decimal,localcontext
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'quadratic-surface-work-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'quadratic-surface-work-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],native_evaluations=0,AD_calls=0,cases=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def decimal(v):return Decimal.from_float(float(v))
def module(item,names):
 p=checked(item);tree=ast.parse(p.read_text());nodes=[n for n in tree.body if isinstance(n,ast.Assign)]
 for n in tree.body:
  if isinstance(n,ast.FunctionDef) and n.name in names:n.decorator_list=[];nodes.append(n)
 namespace={};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),namespace);return namespace
def gaussian(matrix,rhs):
 a=[list(row)+[value] for row,value in zip(matrix,rhs,strict=True)]
 for i in range(4):
  factor=a[i][i];a[i]=[v/factor for v in a[i]]
  for j in range(4):
   if j!=i:
    factor=a[j][i];a[j]=[x-factor*y for x,y in zip(a[j],a[i],strict=True)]
 return [row[-1] for row in a]
try:
 checked(SPEC['producer']);accepted=load(SPEC['accepted_native']);audit=load(SPEC['accepted_audit']);a,b=arrays(accepted['initial']),arrays(accepted['endpoint']);s=accepted['settings'];check(audit['complete_native_capped_primal_verified'],'accepted captured physical column source');r=(slice(2,-2),slice(2,-2));energy=a['tke'][r][...,int(a['tau'])];ij=np.unravel_index(np.argmax(np.sum(energy,axis=-1)),energy.shape[:2]);index=(ij[0]+2,ij[1]+2);old=b['research_capped_premix_temp'][index];salt=b['research_capped_premix_salt'][index];k=b['kappaH'][index];h=a['dzt'];d=a['dzw'];z=a['zt'];dt=s['dt_mom'];area=a['area_t'][index];rho=s['rho_0'];g=s['grav'];check(np.all(salt==35) and np.all(np.diff(old)>0) and np.all(k>=0),'stable constant-salinity captured column and physical mixing coefficient')
 p=checked(SPEC['cn_helper']);node=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='cn');exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),globals())
 linear=module(SPEC['linear_source'],{'linear_eq_of_state_rho','linear_eq_of_state_dyn_enthalpy','linear_eq_of_state_drhodT'});nonlinear=module(SPEC['nonlinear_source'],{'nonlin1_eq_of_state_rho','nonlin1_eq_of_state_dyn_enthalpy','nonlin1_eq_of_state_drhodT'})
 report['selected_column']=dict(physical_index=list(map(int,ij)),selection='First maximum of captured initial vertically summed TKE,chosen before evaluating nonlinear energy.',temperature=old.tolist(),salt=salt.tolist(),kappaH=k.tolist(),dzt=h.tolist(),dzw=d.tolist(),zt=z.tolist(),area_m2=float(area),dt_seconds=dt);np.savez_compressed(OUT/'input.npz',temperature=old,salt=salt,kappa=k,dzt=h,dzw=d,zt=z);report['input']=ref(OUT/'input.npz');save()
 for eos,forcing in [(1,1e-4),(2,0.),(2,1e-4),(2,-1e-4)]:
  coefficient=k
  ns=linear if eos==1 else nonlinear;prefix='linear' if eos==1 else 'nonlin1';getrho=ns[prefix+'_eq_of_state_rho'];getHd=ns[prefix+'_eq_of_state_dyn_enthalpy'];getalpha=ns[prefix+'_eq_of_state_drhodT'];beta=ns['betaT'];quadratic=0. if eos==1 else ns['betaTs'];reference=ns['theta0'];end=cn(old,coefficient,h,d,dt,forcing);mid=(old.astype(L)+end.astype(L))/2;flux=coefficient[:-1].astype(L)*np.diff(mid)/d[:-1].astype(L)
  with localcontext() as ctx:
   ctx.prec=80;D=decimal;matrix=[[Decimal(int(i==j)) for j in range(4)] for i in range(4)]
   for j in range(3):
    c=D(dt)*D(coefficient[j])/D(d[j])/2;matrix[j][j]+=c/D(h[j]);matrix[j][j+1]-=c/D(h[j]);matrix[j+1][j+1]+=c/D(h[j+1]);matrix[j+1][j]-=c/D(h[j+1])
   rhs=[2*D(old[i])-sum(matrix[i][j]*D(old[j]) for j in range(4)) for i in range(4)];rhs[-1]+=D(dt)*D(forcing)/D(h[-1]);precise=gaussian(matrix,rhs);check(np.allclose(end,np.array([float(v) for v in precise]),rtol=1e-12,atol=1e-11),'independent80digitCN equation')
   oldD,endD=[D(v) for v in old],[D(v) for v in end];midD=[(x+y)/2 for x,y in zip(oldD,endD,strict=True)];delta=sum(D(rho)*D(area)*D(h[i])*D(g)*D(z[i])*(-D(beta)*(endD[i]-oldD[i])-D(quadratic)*(endD[i]-oldD[i])*(endD[i]+oldD[i]-2*D(reference))) for i in range(4));exact=L(str(delta))
   oracle_density=np.array([float(-D(rho)*(D(beta)*(t-D(reference))+D(quadratic)*(t-D(reference))**2)) for t in endD]);check(np.allclose(getrho(salt,end),oracle_density,rtol=1e-12,atol=1e-11),'actualEOSsource matches independent nonlinear density')
   oracle_H=np.array([float(D(g)*D(z[i])*(-D(beta)*(endD[i]-D(reference))-D(quadratic)*(endD[i]-D(reference))**2)) for i in range(4)]);check(np.allclose(getHd(salt,end,abs(z)),oracle_H,rtol=1e-12,atol=1e-11),'actualEOSdynamicenthalpy matches independent formula')
  oldrho=getrho(salt.astype(L),old.astype(L));newrho=getrho(salt.astype(L),end.astype(L));nmid=-L(g)/L(rho)*(np.diff(oldrho)+np.diff(newrho))/(2*d[:-1].astype(L));buoyancy=L(rho)*L(area)*L(dt)*np.sum(coefficient[:-1].astype(L)*nmid*d[:-1].astype(L));check(np.all(nmid>0),'actual nonlinear stratification remains stable')
  alpha=getalpha() if eos==1 else getalpha(mid);alpha_end=getalpha() if eos==1 else getalpha(end.astype(L));integrated=-z.astype(L)*alpha;interior=L(g)*L(area)*L(dt)*np.sum(flux*np.diff(integrated));boundary_mid=L(g)*L(z[-1])*L(alpha if eos==1 else alpha[-1])*L(forcing)*L(area)*L(dt);boundary_end=L(g)*L(z[-1])*L(alpha_end if eos==1 else alpha_end[-1])*L(forcing)*L(area)*L(dt);conversion=interior-buoyancy;candidate=interior+boundary_mid;current=interior+boundary_end;inventory=np.sum((end.astype(L)-old.astype(L))*h.astype(L))-L(dt)*L(forcing);bound=L(SPEC['PE_recovery_bound_J']);check(abs(inventory)<=L('1e-12')*max(1,abs(np.sum(old.astype(L)*h.astype(L)))),'original forced tracer inventory');check(abs(exact-candidate)<=bound,'finite centered boundary plus interior enthalpy identity under original bound')
  case=dict(eos=eos,forcing_temp_K_m_s=forcing,temperature=end.tolist(),finite_dynamic_enthalpy_change_J=str(delta),interior_enthalpy_transfer_J=float(interior),turbulent_buoyancy_work_J=float(buoyancy),separate_nonlinear_conversion_J=float(conversion),centered_boundary_input_J=float(boundary_mid),current_endpoint_boundary_input_J=float(boundary_end),centered_finite_recovery_error_J=float(exact-candidate),endpoint_finite_recovery_error_J=float(exact-current),original_PE_bound_J=float(bound));report['cases'].append(case);save()
  if eos==1 or forcing==0:check(abs(exact-current)<=bound,'linear or zero-forcing control retains endpoint identity')
  else:check(abs(exact-current)>bound,'endpoint nonlinear boundary work fails at original forcing scale')
 report.update(status='verified',quadratic_signed_surface_discriminator_verified=True,endpoint_boundary_coefficient_insufficient=True,centered_surface_identity_verified=True,scope='One captured nonlinear native column,original coefficient and H,transport suppressed,heat forcing0andplus/minus1e-4,andlinearEOSpositivecontrol. Actual source thermodynamic derivatives and independent80digitforcedCN/energy calculation show the centered boundary identity. No coupled signed-forcing native interval,derivative,numerical refinement,global or adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','quadratic_signed_surface_discriminator_verified','endpoint_boundary_coefficient_insufficient','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
