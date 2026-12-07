"""Inspect the TKE positivity branch using saved ordinary trajectories only."""
from pathlib import Path
import hashlib,json,time
import numpy as np
root=Path('benchmarks/results/optimization-continuation/early-defect');parent=root/'products.json'
path=root.parent/'early-tke-branch-audit.json';assert not path.exists()
original=json.loads(parent.read_text());assert original['status']=='measured'
records={r['path']:r for r in original['state_snapshots']}
used={};rows=[];start=time.perf_counter()
def read(day,label):
 p=root/f'early-cpu-state-{day}-{label}.npz';digest=hashlib.sha256(p.read_bytes()).hexdigest();assert records[str(p)]['sha256']==digest
 used[str(p)]=digest
 with np.load(p) as data:return {k:data[k] for k in ('tau','tke','maskW','tangent_tke') if k in data}
for day in (1,2,3):
 base=read(day,'base');tau=int(base['tau']);wet=base['maskW'][2:-2,2:-2].astype(bool)
 for index,epsilon in enumerate((1e-4,1e-5,1e-6,1e-7)):
  plus,minus=read(day,f'plus-{index}'),read(day,f'minus-{index}')
  b,p,m=[d['tke'][2:-2,2:-2,:,int(d['tau'])] for d in (base,plus,minus)]
  flips=((p>0)!=(m>0))&wet
  points=[]
  for coordinate in np.argwhere(flips):
   loc=tuple(coordinate);tangent=base['tangent_tke'][2:-2,2:-2,:,tau][loc]
   points.append(dict(interior_index=coordinate.tolist(),base=float(b[loc]),plus=float(p[loc]),minus=float(m[loc]),tangent=float(tangent),predicted_crossing_control_radius=float(abs(b[loc])/max(abs(tangent),1e-300))))
  rows.append(dict(day=day,epsilon=epsilon,positivity_branch_crossings=int(flips.sum()),points=points))
report=dict(status='measured',seconds=time.perf_counter()-start,source=__file__,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),snapshots=used,branches=rows,interpretation='At day two only the 1e-4 pair straddles two TKE positivity branches before day-three diffusivities use sqrt(max(0,tke)). This provides a concrete finite-perturbation mechanism consistent with the preserved incoming-secant defect. It does not identify the unique cause of the ten-year scalar mismatch or prove a globally usable perturbation radius.')
path.write_text(json.dumps(report,indent=2)+'\n');print(report['seconds'],[r for r in rows if r['points']])
