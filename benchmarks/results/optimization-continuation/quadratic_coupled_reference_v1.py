"""One nonlinear finite-bank reference root with explicit conversion accounting."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
from pathlib import Path
import ast,hashlib,json,time,traceback,sys
import numpy as np
import scipy
from quadratic_thermodynamics_v1 import from_snapshot,stratification,density,enthalpy,mixing_energy
from quadratic_finite_background_reference_v1 import conditional
B=Path(__file__).resolve().parent;SP=B/'quadratic-coupled-reference-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'quadratic-coupled-reference-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,local_roots=0,conditional_integrations=0,iterations=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def arrays(name,values):
 p=OUT/(name+'.npz');np.savez_compressed(p,**values);return ref(p)
def work(k,v):return L(s['rho_0'])*L(s['dt_mom'])*np.sum(k[:,:3].astype(L)*v['nmid'][:,:3].astype(L)*data['volume'][:,:3].astype(L))
def moments(k,method):
 report['conditional_integrations']+=1;check(report['conditional_integrations']<=33,'bounded one-root conditional integrations');return conditional(data,s,k,cn,limits,method=method)
try:
 checked(SPEC['producer'])
 for item in SPEC['sources']:checked(item)
 change=SPEC['reference_change'];text=checked(change['parent']).read_text()
 for a,b in change['replacements']:text=text.replace(a,b)
 check(text==checked(change['derived']).read_text(),'only nonlinear stratification and import change to reference equations')
 for item,names in [(SPEC['cn_helper'],{'cn'}),(SPEC['physical_helper'],{'physical'})]:
  path=checked(item);nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),globals())
 raw=load(SPEC['accepted_native']);audit=load(SPEC['accepted_audit']);original=read(raw['initial']);endpoint=read(raw['endpoint']);check(audit['complete_native_capped_primal_verified'],'accepted incoming meridional physical fields');a={n:original[n].copy() for n in SPEC['reference_input_fields']};a['forc_temp_surface'][:]=0.;a['forc_salt_surface'][:]=0.;s=dict(raw['settings'],eq_of_state_type=2);report['input']=arrays('input',a);report['settings']=s;report['runtime']=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,affinity=sorted(os.sched_getaffinity(0)));check(all(np.array_equal(a[n],original[n]) for n in a if n not in ('forc_temp_surface','forc_salt_surface')),'only declared surface forcings differ in retained reference inputs')
 data=from_snapshot(a,s);crit=SPEC['physical_criteria'];CONSTANTS=dict(zt=a['zt']);limits=np.array([40.,100.,160.,80.]);check(data['shape']==(64,2,4) and np.all(data['npre']>0) and np.all(data['energy']>=0) and np.all(data['bank']>=0),'stable nonlinear initial reference and nonnegative stores')
 path=checked(SPEC['EOS2_source']);tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,ast.Assign)]
 for node in tree.body:
  if isinstance(node,ast.FunctionDef) and node.name in ('nonlin1_eq_of_state_rho','nonlin1_eq_of_state_dyn_enthalpy'):node.decorator_list=[];nodes.append(node)
 namespace={};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace);pre=data['pre'];check(np.allclose(density(pre['temp'],pre['salt'],s),namespace['nonlin1_eq_of_state_rho'](pre['salt'],pre['temp']),rtol=1e-12,atol=1e-11),'independent EOS2density agrees with actual frozen source');check(np.allclose(enthalpy(pre['temp'],pre['salt'],a['zt'],s),namespace['nonlin1_eq_of_state_dyn_enthalpy'](pre['salt'],pre['temp'],abs(a['zt'])),rtol=1e-12,atol=1e-11),'independent nonlinear dynamic enthalpy agrees with source')
 k=endpoint['kappaM'][2:-2,2:-2].reshape(-1,4).copy();report.update(stage='recoupled-nonlinear-root',local_roots=1);save()
 for iteration in range(32):
  v=moments(k,'DOP853');error=float(np.max(abs(k-v['target'])/np.maximum(k,v['target'])));work_error=float(abs(work(k,v)-work(v['target'],v)));report['iterations'].append(dict(iteration=iteration+1,root_relative=error,moment_work_J=work_error));save()
  if error<=1e-13 and work_error<=.01:break
  k=v['target']
 check(error<=1e-13 and work_error<=.01,'original root and .01Jwork convergence');first=physical(data,s,k,v,crit,limits);other=moments(k,'RK45');second=physical(data,s,k,other,crit,limits);check(all(np.allclose(v[n],other[n],rtol=1e-11,atol=1e-16) for n in ('end','mean','target','heat')),'original independent nonlinear moment criteria');check(abs(work(k,v)-work(k,other))<=L('.01') and abs(work(k,other)-work(other['target'],other))<=L('.01'),'original independent nonlinear point-work precision')
 fields=dict(k=k,**{n:other[n] for n in ('temp','salt','nmid','u','v','production','end','mean','target','heat','transport','background','background_factor','stress')});fields['nonlinear_conversion']=mixing_energy(data,s,k,other,a['zt'])['conversion_rate'];report['solution']=arrays('solution',fields);report.update(status='verified',stage='complete',quadratic_recoupled_reference_physical_verified=True,physical=first,independent_physical=second,mixing_work_J=float(work(k,other)),scope='One recoupled128column/512energy-node capped finite-bank reference with actual temperature-quadratic EOS2,nonzero meridional flow and zero surface forcing through oneH. Separate nonlinear conversion closes finite CNdynamicenthalpy and total reference energy; it does not supply TKE. Independent DOP853/RK45moments pass. No complete native nonlinear interval,derivative,physical heat-reservoir interpretation,pressure-dependent EOS,global or adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','local_roots','conditional_integrations','quadratic_recoupled_reference_physical_verified','mixing_work_J','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
