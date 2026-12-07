"""Reconstruct independent refinement-axis transports and physical matching."""
import hashlib,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent

def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
path=root/'passage-resolution-axes-gpu/result.json';r=json.loads(path.read_text());assert r['status']=='measured';checked(r['specification']);checked(r['producer']);assert all(x['bitwise'] for x in r['checks'][0]['detail'])
flows={};rows=[]
for row in r['runs']+[dict(r['reference']['run'],horizontal_refinement=4,vertical_refinement=4)]:
 h,v=row['horizontal_refinement'],row['vertical_refinement'];assert row['dt_seconds']==75
 with np.load(checked(row['initial'])) as a,np.load(checked(row['endpoint'])) as b:
  assert a['temp'].shape[:3]==(12*h+4,12*h+4,16*v)
  np.testing.assert_allclose(a['dxt'],10000/h,rtol=0,atol=0);np.testing.assert_allclose(a['dzt'],50/v,rtol=0,atol=0)
  expected=np.full((12*h,12*h),800.);expected[6*h:7*h]=0;expected[6*h:7*h,4*h:8*h]=175
  np.testing.assert_allclose(a['ht'][2:-2,2:-2],expected,rtol=0,atol=1e-12)
  volume=a['area_t'][2:-2,2:-2,None]*a['dzt']*a['hfacT'][2:-2,2:-2];np.testing.assert_allclose(volume.sum(),132e8*800+4e8*175,rtol=1e-14)
  inv=np.array([np.sum(a[n][2:-2,2:-2,:,int(a['tau'])]*volume) for n in ('temp','salt')]);final_inv=np.array([np.sum(b[n][2:-2,2:-2,:,int(b['tau'])]*volume) for n in ('temp','salt')]);assert np.max(abs((final_inv-inv)/inv))<=1e-12
  opening=(6*h+1,slice(2,-2));u=b['u'][opening+(slice(None),int(b['tau']))].astype(np.longdouble);area=b['dyt'][2:-2,None]*b['dzt']*b['hfacU'][opening]
  east=np.sum(np.maximum(u,0)*area,dtype=np.longdouble)/1e6;west=np.sum(np.maximum(-u,0)*area,dtype=np.longdouble)/1e6;flow=np.asarray([east,west,min(east,west)],dtype=float);np.testing.assert_allclose(flow,np.asarray(row['flow_sv'])[[0,1,3]],rtol=1e-12,atol=1e-12)
  assert int(b['itt'])==192 and float(b['time'])==14400
  flows[h,v]=flow;rows.append(dict(horizontal_refinement=h,vertical_refinement=v,paired_exchange_sv=float(flow[2]),excavation_volume_m3=7e10,entrance_area_m2=float(area.sum()),initial_inventory=inv.tolist()))
comparisons=[]
for row in r['comparisons']:
 error=abs((flows[tuple(row['left'])]-flows[tuple(row['right'])])/flows[tuple(row['right'])]);np.testing.assert_allclose(error,row['relative_errors'],rtol=1e-12,atol=1e-14);assert bool(np.all(error<=.1))==row['original_ten_percent_screen'];comparisons.append(dict(axis=row['axis'],relative_errors=error.tolist(),passes_ten_percent=bool(np.all(error<=.1))))
assert all(not x['passes_ten_percent'] for x in comparisons if x['axis']=='horizontal');assert all(x['passes_ten_percent'] for x in comparisons if x['axis']=='vertical')
result=dict(status='passed',producer=ref(__file__),parent=ref(path),guard=ref(root/'passage-resolution-axes-gpu-guard.json'),runs=rows,comparisons=comparisons,decision='At common75s timestep, horizontal refinement changes paired exchange43.2%, while vertical refinement changes it1.69-1.74%. Horizontal resolution dominates these tested pairs after correcting partial-cell rest. This attributes the measured refinement effect without resolving the continuum flow or uniquely identifying its physical mechanism. No optimization admitted.',new_ocean_steps=0,original_failures_retained=True)
(root/'passage-resolution-axes-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
