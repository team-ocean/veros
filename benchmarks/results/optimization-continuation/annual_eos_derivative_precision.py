"""Compare saved-input EOS derivative arithmetic with extended complex step."""
import ast,hashlib,json,time,types
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent;directory=root/'annual-eos-derivative-precision-cpu';directory.mkdir(exist_ok=False);started=time.perf_counter()
def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
specpath=root/'annual-eos-derivative-precision-specification.json';spec=json.loads(specpath.read_text());parent=json.loads(checked(spec['parent']).read_text());neutral=json.loads(checked(spec['neutral']).read_text());precision=json.loads(checked(spec['precision']).read_text());source=Path('veros/core/density/gsw.py');assert ref(source)['sha256']==parent['provenance']['source_sha256'][str(source)]
tree=ast.parse(source.read_text());tree.body=[x for x in tree.body if not isinstance(x,(ast.Import,ast.ImportFrom))]
for node in tree.body:
 if isinstance(node,ast.FunctionDef):node.decorator_list=[]
namespace=dict(npx=np,safe_sqrt=np.sqrt,runtime_settings=types.SimpleNamespace(pyom_compatibility_mode=False));exec(compile(ast.fix_missing_locations(tree),'<source-gsw-numpy>','exec'),namespace)
with np.load(checked(parent['prepared_state'])) as a:pressure=np.abs(a['zt'])[None,None,:].copy();wet=a['maskT'].astype(bool)
rows=[];h=np.longdouble('1e-24')
with np.load(checked(neutral['baseline_tracer_frames'])) as archive:
 for prior in precision['frames']:
  step=prior['relative_step']-1;t=archive[f'temp-{step:03d}'];s=archive[f'salt-{step:03d}'];t80=t.astype(np.longdouble);s80=s.astype(np.longdouble);p80=pressure.astype(np.longdouble)
  # At wet points sqrt(S) is analytic. Land zeros are excluded from comparisons.
  with np.errstate(invalid='ignore',divide='ignore'):
   for name,argument in [('T',t80),('S',s80)]:
    function=namespace['gsw_drhod'+name];original=function(s,t,pressure);extended=function(s80,t80,p80)
    args=[s80.astype(np.clongdouble),t80.astype(np.clongdouble),p80]
    args[1 if name=='T' else 0]+=np.clongdouble(1j)*h
    reference=np.imag(namespace['gsw_rho'](*args))/h
    args64=[s.astype(np.complex128),t.astype(np.complex128),pressure];args64[1 if name=='T' else 0]+=1j*float(h)
    stable=np.imag(namespace['gsw_rho'](*args64))/float(h)
    eold=abs(original.astype(np.longdouble)-reference)[wet];estable=abs(stable.astype(np.longdouble)-reference)[wet];eformula=abs(extended-reference)[wet]
    payload=directory/f'step-{step:03d}-{name}.npz';np.savez_compressed(payload,original=original,stable=stable,reference=reference,extended_original=extended,wet=wet)
    rows.append(dict(relative_step=step+1,derivative=name,wet_points=int(wet.sum()),original_max_error=float(eold.max()),stable_max_error=float(estable.max()),original_RMS_error=float(np.sqrt(np.mean(eold**2))),stable_RMS_error=float(np.sqrt(np.mean(estable**2))),extended_original_max_error=float(eformula.max()),maximum_improvement=float(eold.max()/max(estable.max(),np.finfo(float).tiny)),arrays=ref(payload)))
result=dict(status='measured',producer=ref(__file__),specification=ref(specpath),source=ref(source),parent=spec['parent'],neutral=spec['neutral'],precision=spec['precision'],mantissa_bits=dict(float64=np.finfo(float).nmant,longdouble=np.finfo(np.longdouble).nmant),complex_step=float(h),samples=rows,new_ocean_steps=0,AD_calls=0,seconds=time.perf_counter()-started,decision='Compare source formulas at the same archived binary64 tracer inputs. This bounds only sampled derivative arithmetic, not the annual response. A materially more accurate stable-anomaly derivative warrants a separately admitted process-local native test; otherwise close this numerical hypothesis.')
(directory/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(status=result['status'],seconds=result['seconds'],samples=[{k:x[k] for k in ('relative_step','derivative','original_max_error','stable_max_error','maximum_improvement')} for x in rows]),indent=2))
