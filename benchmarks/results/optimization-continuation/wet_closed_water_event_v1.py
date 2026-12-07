"""Archive native closed-water events and unchanged legacy controls."""
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path
import numpy as np

B = Path(__file__).resolve().parent
R = B.parents[2]
SP = B / 'wet-closed-water-event-v1-specification.json'
S = json.loads(SP.read_text())
OUT = B / 'wet-closed-water-event-v1-cpu'
OUT.mkdir(exist_ok=False)
START = time.perf_counter()
r = dict(status='running', geometry_calls=0, model_calls=0, AD_calls=0, GPU_calls=0, events=[])
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])==item
 return Path(item['path'])
def archive(name, values):
 p=OUT/(name+'.npz');np.savez_compressed(p,**{n:np.asarray(v) for n,v in values.items()})
 assert p.stat().st_size < S['budget']['maximum_archive_bytes']
 return ref(p)
def save():
 r['seconds']=time.perf_counter()-START
 (OUT/'result.json').write_text(json.dumps(r,indent=2)+'\n')
try:
 for item in S['sources']:checked(item)
 checked(S['producer'])
 legacy=json.loads(checked(S['legacy']).read_text())
 from benchmarks.ad_demos.baseline import configure
 configure('cpu')
 import jax
 import jax.numpy as jnp
 sys.path.insert(0,str(R/'test'))
 from component_pooling_test import three_basins
 prepared,initial,channel=three_basins()
 with np.load(checked(legacy['initial']),allow_pickle=False) as saved:
  initial=prepared.replace_variables(initial,**{n:jnp.asarray(saved[n]) for n in saved.files})
 r.update(producer=ref(__file__),specification=ref(SP),gravity=prepared._template.settings.grav,fields=legacy['fields'],runtime=dict(jax=jax.__version__,numpy=np.__version__,devices=[str(d) for d in jax.devices()],dtype=str(initial.variables.temp.dtype)),initials={})
 for seed,levels in S['pressure_seeds_m'].items():
  pressure=initial.variables.maskT[..., -1,None]*r['gravity']*jnp.asarray(levels)[None,None,:]
  before=prepared.replace_variables(initial,psi=pressure,ssh=pressure[...,initial.variables.tau]/r['gravity'])
  r['initials'][seed]=archive(seed+'-initial',dict(before.variables.items()))
  for mode in (('domain','components','closed') if seed=='zero' else ('components','closed')):
   policy='components' if mode=='closed' else mode
   conserve=('temp','salt','momentum')+(('water',) if mode=='closed' else ())
   compiled=jax.jit(lambda depth:prepared.with_wet_geometry(before,opening_m=depth,channel=channel,redistribution=policy,conserve=conserve))
   for depth in S['opening_depths_m']:
    r['geometry_calls']+=1
    assert r['geometry_calls']<=S['budget']['maximum_geometry_calls']
    result=compiled(jnp.asarray(depth,dtype=initial.variables.dzt.dtype))
    jax.block_until_ready(result);prepared.check_status(result)
    values=dict(result.variables.items())
    if seed=='zero' and mode!='closed':
     event=next(e for e in legacy['events'] if e['policy']==mode and e['depth_m']==depth)
     with np.load(checked(event['arrays']),allow_pickle=False) as saved:
      assert set(saved.files)==set(values)
      assert all(np.array_equal(saved[n],np.asarray(values[n])) for n in values),'legacy '+mode
    r['events'].append(dict(seed=seed,mode=mode,depth_m=depth,arrays=archive(seed+'-'+mode+'-'+str(depth),values)))
    save()
 r.update(status='measured_native_closed_water',scope='Native linear free-surface water storage plus unchanged reference-volume tracer/momentum convention. No variable-volume tracer, energy, excavation, or original passage adoption.')
except Exception as e:
 r.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
finally:save()
print(json.dumps({k:r.get(k) for k in ('status','geometry_calls','seconds','error')}),flush=True)
if r['status']!='measured_native_closed_water':raise SystemExit(1)
