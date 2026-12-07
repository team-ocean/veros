"""Separate EOS5 finite-energy arithmetic, centered conversion and column-solve errors."""
from pathlib import Path
import ast,hashlib,json,time,traceback,types,zipfile
import numpy as np
import sys
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
B=Path(__file__).resolve().parent;SP=B/'eos5-column-energy-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-column-energy-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,numpy_column_solves=0,high_precision_column_solves=0,pressure_integrals=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def functions(text,backend):
 tree=ast.parse(text);nodes=[]
 for n in tree.body:
  if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and (n.targets[0].id.startswith('v') or n.targets[0].id=='rho0'):nodes.append(n)
  if isinstance(n,ast.FunctionDef) and n.name in ('gsw_rho','gsw_dyn_enthalpy','gsw_dHdT','gsw_dHdS'):n.decorator_list=[];nodes.append(n)
 g=dict(npx=backend,safe_sqrt=backend.sqrt,runtime_settings=types.SimpleNamespace(pyom_compatibility_mode=False));exec(compile(ast.Module(body=nodes,type_ignores=[]),'archived-gsw','exec'),g)
 if backend is not np:
  for n in list(g):
   if n=='rho0' or (n.startswith('v') and n[1:].isdigit()):g[n]=mp.mpf(g[n])
 return g
def matrix(h,d,k,number,eye):
 n=len(h);A=eye(n)*number(0)
 for j in range(n-1):
  q=number(float(k[j]))/number(float(d[j]));A[j,j]-=q/number(float(h[j]));A[j,j+1]+=q/number(float(h[j]));A[j+1,j]+=q/number(float(h[j+1]));A[j+1,j+1]-=q/number(float(h[j+1]))
 return A
def reference_energy(oldT,oldS,newT,newS,p,h,rho,area,dps):
 with mp.workdps(dps):
  G=functions(TEXT,MP);rho0=G['rho0'];total=mp.mpf(0)
  for j in range(len(h)):
   ot,os,nt,ns=(mp.mpf(v[j]) for v in (oldT,oldS,newT,newS));pressure=mp.mpf(float(p[j]));delta=mp.quad(lambda x:10000*(1/(rho0+G['gsw_rho'](ns,nt,x))-1/(rho0+G['gsw_rho'](os,ot,x))),[0,pressure]);report['pressure_integrals']+=1;total+=delta*mp.mpf(float(h[j]))
  return +total*mp.mpf(rho)*mp.mpf(area)
try:
 checked(SPEC['producer']);floor=load(SPEC['floor_result']);check(floor['global_stable_unfunded_diffusivity_floor_verified'],'accepted global floor ownership');historical=load(SPEC['historical_parent']);s=historical['response_settings'];archive=checked(floor['archived_sources'])
 with zipfile.ZipFile(archive) as z:TEXT=z.read('veros/core/density/gsw.py').decode();check(hashlib.sha256(TEXT.encode()).hexdigest()==historical['provenance']['source_sha256']['veros/core/density/gsw.py'],'exact archived48termEOS5')
 with np.load(checked(floor['selected_column']['profiles']),allow_pickle=False) as z:a={n:z[n] for n in z.files}
 kb=int(a['kbot'])-1;old=int(a['taum1']);t0=a['temp'][kb:,old];s0=a['salt'][kb:,old];h=a['dzt'][kb:];d=a['dzw'][kb:];p=abs(a['zt'][kb:]);k=a['kappaH'][kb:].copy();k[-1]=0;area=float(a['area_t']);rho=float(s['rho_0']);dt=float(s['dt_tracer']);check(np.all(t0>-12) and np.all(s0>.1) and len(t0)==14 and s['eq_of_state_type']==5 and dt==86400 and s['dt_mom']==1800,'actual14wetlevelEOS5column,unclippedthermodynamics and exact unequal clocks');A=matrix(h,d,k,float,np.eye);I=np.eye(len(h));left=I-dt/2*A;right=I+dt/2*A;t1=np.linalg.solve(left,right@t0);sref=float(s0[0]);s1=sref+np.linalg.solve(left,right@(s0-sref));report['numpy_column_solves']=2
 for oldv,new in ((t0,t1),(s0,s1)):check(abs(np.sum((new.astype(np.longdouble)-oldv)*h))<=1e-12*max(1,abs(np.sum(oldv.astype(np.longdouble)*h))),'original isolated column inventory')
 mp.mp.dps=80;MP=types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max);G=functions(TEXT,MP);F=functions(TEXT,np);Am=matrix(h,d,k,mp.mpf,mp.eye);Im=mp.eye(len(h));lm=Im-mp.mpf(dt)/2*Am;rm=Im+mp.mpf(dt)/2*Am;t0m=mp.matrix([mp.mpf(float(v)) for v in t0]);s0m=mp.matrix([mp.mpf(float(v)) for v in s0]);t1m=mp.lu_solve(lm,rm*t0m);s1m=mp.lu_solve(lm,rm*s0m);report['high_precision_column_solves']=2;check(np.allclose(t1,[float(v) for v in t1m],rtol=1e-12,atol=1e-11) and np.allclose(s1,[float(v) for v in s1m],rtol=1e-12,atol=1e-11),'original native-equation column endpoint comparison');report.update(stage='independent-pressure-integrals');save();exact50=reference_energy(t0m,s0m,t1m,s1m,p,h,rho,area,50);exact80=reference_energy(t0m,s0m,t1m,s1m,p,h,rho,area,80);fixed50=reference_energy(t0,s0,t1,s1,p,h,rho,area,50);fixed80=reference_energy(t0,s0,t1,s1,p,h,rho,area,80);oracle_uncertainty=max(abs(exact80-exact50),abs(fixed80-fixed50));check(oracle_uncertainty<=mp.mpf('.01'),'independent finite-energy oracle resolves original.01Jpoint budget');analytic_mp=mp.mpf(0);centered=mp.mpf(0)
 for j in range(len(h)):
  P=mp.mpf(float(p[j]));weight=mp.mpf(rho)*mp.mpf(area)*mp.mpf(float(h[j]));analytic_mp+=weight*(G['gsw_dyn_enthalpy'](s1m[j],t1m[j],P)-G['gsw_dyn_enthalpy'](s0m[j],t0m[j],P));tm=(t1m[j]+t0m[j])/2;sm=(s1m[j]+s0m[j])/2;centered+=weight*(G['gsw_dHdT'](sm,tm,P)*(t1m[j]-t0m[j])+G['gsw_dHdS'](sm,tm,P)*(s1m[j]-s0m[j]))
 check(abs(analytic_mp-exact80)<=mp.mpf('.01'),'independent pressure integral versus high-precision analytic enthalpy');native=rho*area*np.sum((F['gsw_dyn_enthalpy'](s1,t1,p).astype(np.longdouble)-F['gsw_dyn_enthalpy'](s0,t0,p).astype(np.longdouble))*h.astype(np.longdouble));arithmetic_error=mp.mpf(float(native))-fixed80;carry_error=fixed80-exact80;centered_error=centered-exact80;bound=mp.mpf(SPEC['PE_recovery_bound_J']);capture=OUT/'column-demand.npz';np.savez_compressed(capture,old_temperature=t0,old_salinity=s0,new_temperature=t1,new_salinity=s1,reference_temperature=np.array([str(v) for v in t1m]),reference_salinity=np.array([str(v) for v in s1m]),dzt=h,dzw=d,pressure_dbar=p,kappaH=k);report.update(status='verified',stage='complete',eos5_column_finite_energy_errors_resolved=True,reference_finite_enthalpy_change_J=float(exact80),fixed_float_endpoint_reference_J=float(fixed80),ordinary_analytic_enthalpy_change_J=float(native),ordinary_enthalpy_arithmetic_error_J=float(arithmetic_error),float_column_endpoint_energy_error_J=float(carry_error),centered_derivative_enthalpy_error_J=float(centered_error),reference_pressure_vs_analytic_error_J=float(analytic_mp-exact80),reference_precision_difference_J=float(oracle_uncertainty),original_PE_recovery_bound_J=float(bound),ordinary_enthalpy_arithmetic_passed=bool(abs(arithmetic_error)<=bound),float_column_endpoint_energy_passed=bool(abs(carry_error)<=bound),centered_conversion_passed=bool(abs(centered_error)<=bound),column=ref(capture),source_column=floor['selected_column'],scope='Isolated actual-profile closed-surface CrankNicolsonfloor-mixing demand probe,not a physical funded rollout. Actual14wetlevels,EOS5,86400stracerclock;1800smomentumclock declared but no momentum/source/energy update. Identical frozen float64EOScoefficients;80digit rationaldensity pressureintegral independentlychecks analyticenthalpy and exactCN. Empty/negative physical reservoirs are not advanced or clipped. Original464.8836Jrecovery and.01Joraclecriteria retained. Scientific misses remainmisses despite verified error attribution.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','eos5_column_finite_energy_errors_resolved','ordinary_enthalpy_arithmetic_error_J','float_column_endpoint_energy_error_J','centered_derivative_enthalpy_error_J','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
