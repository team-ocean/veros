"""Independent operator harness for the constant-preserving salt CN variant."""
import ast,hashlib,json,os,time,traceback
from pathlib import Path
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from native_background_simulation_v1 import simulation
from veros.core import utilities
from veros.core.operators import numpy as npx,at,update
B=Path(__file__).resolve().parent;SP=B/'native-background-constant-salt-operator-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-background-constant-salt-operator-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',native_steps=0,operator_calls=0,operator_AD_calls=0)
def ref(p):
 p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
try:
 checked(SPEC['producer']);raw=json.loads(checked(SPEC['native_probe']).read_text());primary=json.loads(checked(raw['specification']).read_text());assert raw['status']=='failed' and 'tangent dtype bool instead' in raw['error'] and raw['native_evaluations']==21 and raw['AD_calls']==3 and len(raw['tangent_steps'])==3 and all(x['passed'] for x in raw['checks']);policy=checked(primary['policy']);checked(primary['simulation_helper']);model=simulation(dt_seconds=primary['dt_seconds']);assert dict(model.state.settings.items())==raw['settings'];saved=read(raw['trajectories'][0]['states'][-1]);namespace=dict(npx=npx,at=at,update=update,utilities=utilities);nodes=sorted([n for n in ast.walk(ast.parse(policy.read_text())) if isinstance(n,ast.FunctionDef) and n.name in ('cn','cn_salt')],key=lambda n:n.lineno);assert len(nodes)==2;exec(compile(ast.Module(body=nodes,type_ignores=[]),str(policy),'exec'),namespace)
 mask=model.state.variables.maskT;profile=jnp.broadcast_to(jnp.array([35.,35.01,35.02,35.03]),mask.shape)*mask;kappa=jnp.asarray(saved['kappaH']);surface=jnp.zeros_like(model.state.variables.forc_salt_surface);report['operator_calls']=1;actual=namespace['cn_salt'](model.state,profile,kappa,mask,surface);report['operator_AD_calls']=1;_,shift=jax.jvp(lambda x:namespace['cn_salt'](model.state,x,kappa,mask,surface),(profile,),(mask.astype(profile.dtype),));path=OUT/'nonconstant-profile.npz';np.savez_compressed(path,old=np.asarray(profile),actual=np.asarray(actual),shift_tangent=np.asarray(shift),kappa=np.asarray(kappa),mask=np.asarray(mask),dzt=np.asarray(model.state.variables.dzt),dzw=np.asarray(model.state.variables.dzw),area_t=np.asarray(model.state.variables.area_t));report.update(status='measured',nonconstant_profile=ref(path),settings=raw['settings'],decision='Correct real-valued constant-shift tangent exercised on nonconstant salt profile with frozen actualCNoperators. Independent denseCN and inventory/shift verification required; no new native integration.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:
 report.update(producer=ref(__file__),specification=ref(SP),seconds=time.perf_counter()-START);(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({n:report.get(n) for n in ['status','native_steps','operator_calls','operator_AD_calls','seconds','error']}))
if report['status']!='measured':raise SystemExit(1)
