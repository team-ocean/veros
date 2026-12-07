"""Independently reconstruct annual ice masks and applied surface forcing."""
import hashlib,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent

def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
path=root/'annual-ice-activity-gpu/result.json';r=json.loads(path.read_text());assert r['status']=='measured' and r['stage']=='complete';spec=json.loads(checked(r['specification']).read_text());checked(r['producer']);parent=json.loads(checked(r['parent']).read_text());scales=json.loads(checked(r['scales']).read_text());sample=next(x for x in scales['derivative_samples'] if x['control']==1 and x['epsilon']==1e-6)
with np.load(checked(parent['prepared_state'])) as a:
 wet=a['maskT'][...,-1];data={n:a[n].copy() for n in ('qnet','qnec','sst_clim','sss_clim')};height=float(a['dzt'][-1])
with np.load(checked(parent['linearization'])) as a:old_baseline=a['values']
with np.load(checked(sample['arrays'])) as a:old={n:a[n].copy() for n in ('plus','minus')}
rows=[];baseline_masks=None
for row in r['trajectories']:
 with np.load(checked(row['arrays'])) as a:
  t=a['time'];assert np.array_equal(t,86400*(360+np.arange(360)));phase=(t%(360*86400))/(30*86400);index=np.floor(phase).astype(int);fraction=(phase-index)[:,None,None]
  monthly={n:(1-fraction)*np.moveaxis(value[...,index],-1,0)+fraction*np.moveaxis(value[...,(index+1)%12],-1,0) for n,value in data.items()}
  raw=(monthly['qnet']+monthly['qnec']*(monthly['sst_clim']-a['temperature']))*wet
  masks=(a['temperature']*wet< -1.8)&(raw<0)
  assert np.array_equal(masks,a['mask'])
  heat=np.where(masks,0,raw/3991.86795711963/parent['settings']['rho_0'])
  salt=np.where(masks,0,(monthly['sss_clim']-a['salinity'])*wet*height/(30*86400))
  errors=[]
  for expected,key in ((heat,'heat_flux'),(salt,'salt_flux')):
   err=float(np.max(abs(expected-a[key]))/max(np.max(abs(expected)),1e-300));assert err<=1e-12;errors.append(err)
  if baseline_masks is None:baseline_masks=masks
  changed=int(np.sum((masks!=baseline_masks)[:,2:-2,2:-2]));assert changed==row['changed_interior_cell_steps']==0
  assert np.array_equal(a['values'],old_baseline if row['label']=='baseline' else old[row['label']])
  active=int(masks[:,2:-2,2:-2].sum());assert active==row['active_ice_cell_steps']
  rows.append(dict(label=row['label'],active_ice_cell_steps=active,changed_ice_cell_steps=changed,heat_flux_relative_error=errors[0],salt_flux_relative_error=errors[1],original_observations_bitwise=True))
assert r['ice_activity_identical'] and r['new_forward_steps']==1080
result=dict(status='passed',producer=ref(__file__),parent=ref(path),guard=ref(root/'annual-ice-activity-gpu-guard.json'),trajectories=rows,decision='Annual ice activity is identical for the original vertical +/-1e-6 pair. Independent monthly forcing reconstruction excludes this switch as its Taylor-floor mechanism. Preserve original admission failure and investigate remaining arithmetic/conditioning hypotheses.',annual_admission_promoted=False,new_model_steps=0)
(root/'annual-ice-activity-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
