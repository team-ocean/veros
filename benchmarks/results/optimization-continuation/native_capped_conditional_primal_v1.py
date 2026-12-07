"""One native capped conditional-moment primal against the saved64cellreference."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import hashlib,json,time,traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from native_capped_conditional_moments_v1 import integrate
B=Path(__file__).resolve().parent;SP=B/'native-capped-conditional-primal-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-capped-conditional-primal-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble
report=dict(status='running',stage='admission',checks=[],native_conditional_calls=0,native_ocean_steps=0,AD_calls=0)
def ref(p):p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(okay,name):report['checks'].append(dict(name=name,passed=bool(okay)));save();assert bool(okay),name
try:
 checked(SPEC['producer']);checked(SPEC['primitive']);coeff=json.loads(checked(SPEC['coefficients']).read_text());checked(coeff['coefficient_source']);checked(coeff['step_source']);check(coeff['stages']==12,'frozen installed SciPyDOP853coefficients')
 proof=json.loads(checked(SPEC['parent']).read_text());check(proof['reference_sensitivity_admitted'],'verified capped spatial/physical/reference-sensitivity prerequisite');data=read(proof['baseline'])
 native=json.loads(checked(SPEC['native_configuration']).read_text());settings=native['settings'];report['settings']=settings;report['provenance']=collect(dict(setup='native_capped_conditional_primal_v1',device='cpu'),source_directory=OUT/'sources');check(jax.config.read('jax_enable_x64') and len(jax.devices())==1 and jax.devices()[0].platform=='cpu','same64bitCPUbackend')
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==native['provenance'][name],'original runtime '+name)
 parameters=np.array([settings['c_k'],settings['c_eps'],settings['mxl_min'],settings['kappaM_max'],float(settings['enable_tke_positive_diffusion'])]);dt=settings['dt_mom'];inputs=[data['energy'],data['production'],data['transport'],data['nmid'],data['limits'],parameters,np.asarray(dt)]
 path=OUT/'conditional-input.npz';np.savez_compressed(path,energy=inputs[0],production=inputs[1],transport=inputs[2],nmid=inputs[3],limits=inputs[4],parameters=parameters,dt_seconds=np.asarray(dt));report['input']=ref(path);report.update(stage='native-conditional-forward',native_conditional_calls=1);save()
 compiled=jax.jit(integrate,static_argnames=('max_trials',));value=compiled(*map(jnp.asarray,inputs),max_trials=SPEC['maximum_RK_trials']);value=jax.tree.map(lambda v:np.asarray(v.block_until_ready()),value);path=OUT/'conditional-output.npz';np.savez_compressed(path,**value);report['output']=ref(path)
 check(int(value['status'])==0 and float(value['time'])==dt,'native bounded solver completed exact interval');check(0<int(value['trials'])<=SPEC['maximum_RK_trials'] and int(value['accepted'])+int(value['rejected'])==int(value['trials']),'bounded actual RKtrial accounting')
 check(float(value['minimum_stage_energy'])>=0 and all(np.isfinite(value[n]).all() and np.all(value[n]>=0) for n in ('endpoint','mean_energy','mean_viscosity','mean_heat')),'strict nonnegative finite native trajectory/moments without clipping')
 mapping=dict(endpoint='end',mean_energy='mean',mean_viscosity='target',mean_heat='heat');errors={}
 for name,reference in mapping.items():
  error=float(np.max(abs(value[name]-data[reference])));errors[name]=error;check(np.allclose(value[name],data[reference],rtol=1e-11,atol=1e-16),'original independent moment parity '+name)
 root=float(np.max(abs(value['mean_viscosity']-data['coefficient'])/np.maximum(value['mean_viscosity'],data['coefficient'])));check(root<=1e-10,'original coupled root parity at frozen input')
 n=data['nmid'].astype(L).copy();n[:,-1]=0;flow=(L(dt)*data['transport'].astype(L)@value['mean_energy'].astype(L).ravel()).reshape(data['energy'].shape);work=L(dt)*value['mean_viscosity'].astype(L)*n;heat=L(dt)*value['mean_heat'].astype(L);balance=data['energy'].astype(L)+L(dt)*data['production'].astype(L)+flow-value['endpoint'].astype(L)-work-heat;scale=np.max(data['energy'].astype(L)+L(dt)*data['production'].astype(L)+np.maximum(flow,0));bank=float(np.max(abs(balance))/scale);check(bank<=500*np.finfo(float).eps,'original local source/transport/work/heat bank identity')
 width=np.array([40.,80.,80.,80.],dtype=L);volume=L(200000/64)*L(200000)*width;native_work=L(settings['rho_0'])*np.sum(work*volume);reference_work=L(settings['rho_0'])*L(dt)*np.sum(data['target'].astype(L)*n*volume);root_work=L(settings['rho_0'])*L(dt)*np.sum(data['coefficient'].astype(L)*n*volume)
 check(abs(native_work-reference_work)<=L('.01') and abs(native_work-root_work)<=L('.01'),'frozen .01Jphysical-work parity')
 report.update(status='measured',stage='complete',moment_maximum_absolute_errors=errors,root_residual=root,physical_bank_relative_error=bank,mixing_work_J=float(native_work),reference_moment_work_J=float(reference_work),reference_root_work_J=float(root_work),work_difference_J=float(native_work-reference_work),statistics={n:float(value[n]) if value[n].dtype.kind=='f' else int(value[n]) for n in ('accepted','rejected','trials','minimum_stage_energy','maximum_attempted_error_norm')},decision='One device-native capped conditional-moment primal passes original moment/root/bank and declared work criteria. Independent saved-output verification required before products/fullnative coupling.',scope='One saved64cellbaseline conditional input, frozen conservative operator/source/midstratification/geometry/coefficients/flag, originalinterval. BoundedadaptiveDOP853JAXscan, no energy clipping. No AD/nativeoceanstep/full-state/time/spatial/adoption promotion.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_conditional_calls','work_difference_J','statistics','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
