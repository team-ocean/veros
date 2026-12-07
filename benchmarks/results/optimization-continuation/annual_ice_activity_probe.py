"""Measure ice forcing activity for the unchanged annual tiny vertical pair."""
import hashlib,json,os
from pathlib import Path
import time,traceback
os.environ.update(JAX_PLATFORMS='cuda,cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='0.65',XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1')
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
root=Path(__file__).resolve().parent;sp=root/'annual-ice-activity-specification.json';spec=json.loads(sp.read_text());directory=root/'annual-ice-activity-gpu';directory.mkdir(exist_ok=False);started=time.perf_counter()
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
parent=json.loads(checked(spec['parent']).read_text());scales=json.loads(checked(spec['scales']).read_text());compat=json.loads(checked(spec['source_compatibility']).read_text())
for name,digest in parent['provenance']['source_sha256'].items():
 current=ref(name)['sha256']
 if current!=digest:
  assert name=='benchmarks/ad_demos/triage.py' and current==compat['current_allowed_sources'][name]
  assert any(x['archived_sha256']==digest and x['restored_AST_identical'] for x in compat['comparisons'])
config=dict(parent['config'],artifact_directory=str(directory));r=dict(status='running',stage='setup',producer=ref(__file__),specification=ref(sp),parent=spec['parent'],scales=spec['scales'],provenance=collect(config,source_directory=directory/'sources'),checks=[],trajectories=[],new_forward_steps=0,AD_calls=0,physical_model_changed=False,noisy_fit_performed=False)
def save():
 r['seconds']=time.perf_counter()-started;(directory/'result.json').write_text(json.dumps(r,indent=2)+'\n')
def arrays(label,**values):
 p=directory/(label+'.npz');np.savez_compressed(p,**values);return ref(p)
def check(name,passed,detail):
 r['checks'].append(dict(name=name,passed=bool(passed),detail=detail));save();assert passed,name
save()
try:
 ocean=ResearchOcean(dict(config,spinup_steps=0),CASES['calibration_trajectory'])
 with np.load(checked(parent['prepared_state'])) as a:ocean.initial=ocean.prepared.replace_variables(ocean.initial,**{name:jnp.asarray(a[name]) for name in a.files})
 provider=Response(ocean,jnp.array([8,9,4]),config).finite_provider();settings=ocean.sim.state.settings
 for name in ('research_heat_mean','research_heat_seasonal','research_salt_mean','research_salt_seasonal'):assert not np.any(np.asarray(getattr(ocean.initial.variables,name)))
 with np.load(checked(parent['linearization'])) as a:old_baseline=a['values']
 sample=next(x for x in scales['derivative_samples'] if x['control']==1 and x['epsilon']==1e-6)
 with np.load(checked(sample['arrays'])) as a:old={name:a[name].copy() for name in ('plus','minus')}
 @jax.jit
 def ice(carry):
  vs=carry.variables;month=(vs.time%(360*86400))/(30*86400);index=jnp.floor(month).astype('int32');fraction=month-index
  monthly=lambda name:(1-fraction)*getattr(vs,name)[...,index]+fraction*getattr(vs,name)[...,(index+1)%12]
  heat=(monthly('qnet')+monthly('qnec')*(monthly('sst_clim')-vs.temp[...,-1,vs.tau]))*vs.maskT[...,-1]
  return (vs.temp[...,-1,vs.tau]*vs.maskT[...,-1]<-1.8)&(heat<0)
 baseline_masks=None
 for label,amplitude in (('baseline',0.),('plus',1e-6),('minus',-1e-6)):
  r['stage']=label;carry,parameters=provider.controls(jnp.asarray([0.,amplitude,0.]),0,0);saved={key:[] for key in ('time','temperature','salinity','mask','heat_flux','salt_flux')};observed=[]
  for index in range(360):
   vs=carry.variables;saved['time'].append(float(vs.time));saved['temperature'].append(np.asarray(vs.temp[...,-1,vs.tau]));saved['salinity'].append(np.asarray(vs.salt[...,-1,vs.tau]));saved['mask'].append(np.asarray(ice(carry)))
   carry,_=ocean.prepared.step(carry,parameters=parameters);ocean.prepared.check_status(carry);r['new_forward_steps']+=1;assert r['new_forward_steps']<=1080
   saved['heat_flux'].append(np.asarray(carry.variables.forc_temp_surface));saved['salt_flux'].append(np.asarray(carry.variables.forc_salt_surface))
   if index+1 in (120,240,360):observed.append(np.asarray(provider.observe(carry)));save()
  values=np.stack(observed);payload={key:np.stack(value) for key,value in saved.items()};masks=payload['mask']
  if baseline_masks is None:baseline_masks=masks
  changed=(masks!=baseline_masks)[:,2:-2,2:-2];counts=changed.sum(axis=(1,2));expected=old_baseline if label=='baseline' else old[label]
  row=dict(label=label,amplitude=amplitude,arrays=arrays(label,values=values,**payload),changed_interior_cell_steps=int(counts.sum()),per_step_changes=counts.tolist(),first_changed_step=None if not counts.any() else int(np.flatnonzero(counts)[0])+1,active_ice_cell_steps=int(masks[:,2:-2,2:-2].sum()));r['trajectories'].append(row)
  check(label+' original annual response bitwise',np.array_equal(values,expected),float(np.max(abs(values-expected))))
 r.update(status='measured',stage='complete',ice_activity_identical=not any(x['changed_interior_cell_steps'] for x in r['trajectories']),decision='Evaluate annual ice activity separately from prior grid and convection exclusions. No mask ablation, new scale, physics change or fit is performed.')
except Exception as error:r.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:r['device_memory']=jax.devices('gpu')[0].memory_stats();save()
print(json.dumps(dict(status=r['status'],seconds=r['seconds'])),flush=True)
