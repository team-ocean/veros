"""Complete native RHSreverse at exactly empty and strictly positive energy states."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import ast,hashlib,json,time,traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from native_capped_rhs_diagnostic_v1 import rhs_program
B=Path(__file__).resolve().parent;SP=B/'native-capped-rhs-reverse-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-capped-rhs-reverse-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();KEYS=('energy','production','transport','nmid','limits','parameters','dt_seconds')
report=dict(status='running',checks=[],native_RHS_reverse_calls=0,AD_calls=0,native_ocean_steps=0,cases=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(okay,name):report['checks'].append(dict(name=name,passed=bool(okay)));save();assert bool(okay),name
try:
 checked(SPEC['producer']);source=checked(SPEC['original_primitive']).read_text();candidate=checked(SPEC['primitive']).read_text();old_rhs=next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef) and n.name=='rhs');new_rhs=next(n for n in ast.walk(ast.parse(candidate)) if isinstance(n,ast.FunctionDef) and n.name=='rhs');check(ast.dump(old_rhs)==ast.dump(new_rhs),'same complete native physical RHS')
 parent=json.loads(checked(SPEC['primal']).read_text());inputs=read(parent['input']);primal=read(parent['output']);seed=np.cos(np.arange(4*inputs['energy'].size)+.5);seed/=np.linalg.norm(seed);seed=jnp.asarray(seed)
 def reverse(*args):
  value,pullback=jax.vjp(rhs_program,*args);return value,pullback(seed)
 compiled=jax.jit(reverse,compiler_options=SPEC['reverse_compiler_options'])
 for label,energy in [('incoming',inputs['energy']),('positive_endpoint',primal['endpoint'])]:
  point=dict(inputs,energy=energy);arguments=tuple(jnp.asarray(point[n]) for n in KEYS);report.update(stage=label,native_RHS_reverse_calls=report['native_RHS_reverse_calls']+1,AD_calls=report['AD_calls']+1);save();value,cotangents=compiled(*arguments);value=np.asarray(value.block_until_ready());cotangents=tuple(np.asarray(v.block_until_ready()) for v in cotangents);path=OUT/(label+'-reverse.npz');np.savez_compressed(path,primal=value,**dict(zip(KEYS,cotangents)))
  report['cases'].append(dict(label=label,empty_energy_count=int(np.sum(energy==0)),minimum_energy=float(energy.min()),output=ref(path),primal_finite=bool(np.isfinite(value).all()),nonfinite_counts={n:int(np.sum(~np.isfinite(v))) for n,v in zip(KEYS,cotangents,strict=True)}));save()
 check(report['native_RHS_reverse_calls']==2,'two frozen RHSreverse calls');report.update(status='measured',stage='complete',decision='Complete physical RHSreverse captured at incoming and positiveendpoint states. This isolates zero-energy constitutive derivatives from the integrated RK/controller reverse; no support promotion.',scope='Two completeinputRHSreverse maps,samefrozen source/operator/Nmid/caps/parametersand native reverse compiler option. Only energy changes to already saved positiveendpoint. No nativeinterval/ADcontraction or scientific acceptance claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({n:report.get(n) for n in ('status','native_RHS_reverse_calls','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
