"""Complete one-step RKreverse with rolled and statically expanded stages."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import ast,hashlib,json,time,traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from native_capped_one_rk_rolled_v1 import one_step as rolled
from native_capped_one_rk_unrolled_v1 import one_step as unrolled
B=Path(__file__).resolve().parent;SP=B/'native-capped-one-rk-reverse-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-capped-one-rk-reverse-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();KEYS=('energy','production','transport','nmid','limits','parameters','dt_seconds');NAMES=('endpoint','mean_energy','mean_viscosity','mean_heat')
report=dict(status='running',checks=[],native_RK_reverse_calls=0,AD_calls=0,native_ocean_steps=0,cases=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(okay,name):report['checks'].append(dict(name=name,passed=bool(okay)));save();assert bool(okay),name
try:
 checked(SPEC['producer']);source=checked(SPEC['original_primitive']).read_text();original=next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef) and n.name=='rhs')
 for item in SPEC['variants'].values():
  candidate=checked(item).read_text();rhs=next(n for n in ast.walk(ast.parse(candidate)) if isinstance(n,ast.FunctionDef) and n.name=='rhs');check(ast.dump(rhs)==ast.dump(original),'identical original physical RHS')
 parent=json.loads(checked(SPEC['primal']).read_text());data=read(parent['input']);arguments=tuple(jnp.asarray(data[n]) for n in KEYS);seed=np.cos(np.arange(4*data['energy'].size)+.5);seed/=np.linalg.norm(seed);seed=tuple(jnp.asarray(v.reshape(data['energy'].shape)) for v in np.split(seed,4));primals=[]
 for label,function in [('rolled',rolled),('unrolled',unrolled)]:
  def reverse(*args):
   value,pullback=jax.vjp(function,*args);return value,pullback((seed,jnp.zeros(6,dtype=jnp.float64)))
  report.update(stage=label,native_RK_reverse_calls=report['native_RK_reverse_calls']+1,AD_calls=report['AD_calls']+1);save();compiled=jax.jit(reverse,compiler_options=SPEC['reverse_compiler_options']);(values,diag),cotangents=compiled(*arguments);values=tuple(np.asarray(v.block_until_ready()) for v in values);diag=np.asarray(diag.block_until_ready());cotangents=tuple(np.asarray(v.block_until_ready()) for v in cotangents);check(diag[0]==0 and diag[1]==float(data['dt_seconds'])/32 and diag[-1]>=0,'same positive complete one-step primal')
  path=OUT/(label+'-reverse.npz');np.savez_compressed(path,**dict(zip(KEYS,cotangents)),**dict(zip(NAMES,values)),diagnostic=diag);row=dict(label=label,output=ref(path),nonfinite_counts={n:int(np.sum(~np.isfinite(v))) for n,v in zip(KEYS,cotangents,strict=True)},primal_finite=all(np.isfinite(v).all() for v in values));report['cases'].append(row);primals.append(values);save()
 check(all(np.allclose(a,b,rtol=1e-11,atol=1e-16) for a,b in zip(*primals,strict=True)),'original moment primal parity between stage implementations');report.update(status='measured',stage='complete',primal_bitwise_exact=all(np.array_equal(a,b) for a,b in zip(*primals,strict=True)),primal_maximum_absolute_differences=[float(np.max(abs(a-b))) for a,b in zip(*primals,strict=True)],decision='One-step complete reverses captured with identical physical equations and seed; stage-loop distinction now testable without longer integration or outputprojection.',scope='Single h=originaldt/32DOP853step,originaldtpartialmomentnormalizer,rolledvsstatic12stages. Complete7inputcotangents/4momentoutputsanddiagnostics,reverseoption0. Diagnostic only,no integratedreverse/physicaladoptionclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({n:report.get(n) for n in ('status','native_RK_reverse_calls','primal_bitwise_exact','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
