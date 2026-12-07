"""Actual isolated production module on the retained scientific counterexamples."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time,traceback
B=Path(__file__).resolve().parent;SP=B/'continuity-prefix-fixed-saved-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'continuity-prefix-fixed-saved-v1-cpu'
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
if len(sys.argv)>1:
 import numpy as np
 sys.path.insert(0,SPEC['worktree'])
 import veros
 from veros import runtime_settings
 from veros.core import transport
 from veros.core.operators import numpy as npx
 backend=sys.argv[1];report=dict(status='running',backend=backend,cases=[]);start=time.perf_counter()
 try:
  assert Path(veros.__file__).resolve().parent==Path(SPEC['worktree'])/'veros';assert runtime_settings.backend==backend
  function=transport.integrate_continuity
  if backend=='jax':
   import jax
   function=jax.jit(function)
  old=json.loads(checked(SPEC['saved_validation']).read_text())
  for row in old['cases']:
   raw=json.loads(checked(row['native']).read_text())
   with np.load(checked(raw['endpoint']),allow_pickle=False) as z:b={n:z[n] for n in z.files}
   t=int(b['tau']);args=[b['u'][...,t],b['v'][...,t]]+[b[n] for n in ('dzt','dxt','dyt','cost','cosu','maskW')];value=np.pad(np.asarray(function(*map(npx.asarray,args))),((1,0),(1,0),(0,0)))
   with np.load(checked(row['arrays']),allow_pickle=False) as z:expected=z['jax']
   path=OUT/(backend+'-'+row['label']+'.npz');np.savez_compressed(path,value=value,expected=expected);same=bool(np.array_equal(value,expected));r=(slice(2,-2),slice(2,-2));area=b['area_t'][r].astype(np.longdouble);surface=value[r][...,-1].astype(np.longdouble);rate=np.sum(surface*area);bound=500*np.longdouble(np.finfo(float).eps)*np.sum(abs(surface*area));report['cases'].append(dict(label=row['label'],arrays=ref(path),bitwise_preserved=same,maximum_difference=float(np.max(abs(value-expected))),surface_rate_m3_s=float(rate),original_volume_bound_m3_s=float(bound)));assert same and abs(rate)<=bound,row['label']
  report.update(status='verified',production_saved_outputs_bitwise_preserved=True,module_path=str(Path(transport.__file__).resolve()))
 except Exception:report.update(status='failed',error=traceback.format_exc())
 finally:report['seconds']=time.perf_counter()-start;(OUT/(backend+'.json')).write_text(json.dumps(report,indent=2)+'\n')
 if report['status']!='verified':raise SystemExit(1)
 raise SystemExit(0)
OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',cases=[],native_model_steps=0,ODE_integrations=0,AD_calls=0)
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
try:
 checked(SPEC['producer'])
 for item in SPEC['sources']:checked(item)
 for backend in ('numpy','jax'):
  env=dict(os.environ,VEROS_BACKEND=backend,VEROS_FLOAT_TYPE='float64',JAX_ENABLE_X64='true',JAX_PLATFORMS='cpu',PYTHONPATH=SPEC['worktree']);log=OUT/(backend+'.log')
  with log.open('w') as stream:result=subprocess.run([sys.executable,__file__,backend],cwd=SPEC['worktree'],env=env,stdout=stream,stderr=subprocess.STDOUT)
  child=json.loads((OUT/(backend+'.json')).read_text());report['cases'].append(dict(backend=backend,returncode=result.returncode,report=ref(OUT/(backend+'.json')),log=ref(log),result=child));save();assert result.returncode==0 and child['production_saved_outputs_bitwise_preserved']
 report.update(status='verified',actual_production_saved_continuity_verified=True,scope='Actual production transport module on four retained512wet-node states in separate NumPy/JAXprocesses. Outputs are bitwise identical to the independently validated research remedy and satisfy original global volume bounds. Input fields,pressure arithmetic and scientific evidence unchanged;continuity accumulation ordering is corrected. No full-model rerun or changed-map derivative claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','actual_production_saved_continuity_verified','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
