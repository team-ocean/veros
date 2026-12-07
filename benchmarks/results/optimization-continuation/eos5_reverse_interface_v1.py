"""One reverse-interface probe on the accepted prepared component."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import hashlib,json,time,traceback
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
from eos5_jax_event_v2 import event_moments
B=Path(__file__).resolve().parent;SP=B/'eos5-reverse-interface-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-reverse-interface-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',checks=[],reverse_attempts=0,compiled_reverse_evaluations=0,CN_solves=0,EOS_calls=0,root_evaluations=0,native_steps=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
try:
 checked(SPEC['producer']);checked(SPEC['kernel']);accepted=load(SPEC['accepted_derivative']);check(accepted['compiled_initial_log_energy_JVP_verified'],'original forward andfinite gates');primal=load(SPEC['compiled_primal']);host=arrays(primal['compiled_inputs']);names=('N','Q','M','bg','fraction','ratio','energy','previous','h','eke_rate','total','ck','ce','mxl_min','mu_floor','mu_max');args=tuple(jnp.asarray(host[k],dtype=jnp.float64) for k in names);check(jax.default_backend()=='cpu' and bool(jax.config.jax_enable_x64),'CPUfloat64reverse runtime')
 # A dimensionless incoming-energy observer has known nonzero forward evidence.
 # This is an interface discriminator, not an independent derivative oracle.
 def objective(*values):return jnp.sum(event_moments(*values)['mean_kh'])
 report.update(stage='compiling-reverse',reverse_attempts=1);save();started=time.perf_counter();compiled=jax.jit(jax.value_and_grad(objective,argnums=tuple(range(16)))).lower(*args).compile();report['compilation_seconds']=time.perf_counter()-started;value,gradient=compiled(*args);jax.block_until_ready((value,gradient));report['compiled_reverse_evaluations']=1;check(all(np.isfinite(np.asarray(x)).all() for x in gradient),'finite fullinputreverse');np.savez_compressed(OUT/'reverse.npz',value=np.asarray(value),**dict(zip(names,map(np.asarray,gradient))));report.update(status='interface_available_not_independently_verified',stage='complete',fields=ref(OUT/'reverse.npz'))
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','reverse_attempts','compiled_reverse_evaluations','seconds','error')}))
if report['status']=='failed':raise SystemExit(1)
