from pathlib import Path
import json,hashlib
import numpy as np
root=Path('benchmarks/results/optimization-m1/derivative-path')
parent=json.loads((root/'long-native-gpu.json').read_text());rows=[]
def upper(d,mask):
 thickness=d['dzt']*mask;top=d['zt']+d['dzt']/2
 return np.clip(top+1000,0,thickness)/np.maximum(thickness,1e-20)
def observe(d,tangent=False):
 prefix='tangent_' if tangent else '';tau=int(d['tau']);lon=(d['xt'][2:-2]+180)%360-180;lat=d['yt'][2:-2]
 north=(lon[:,None]>-80)&(lon[:,None]<20)&(lat[None,:]>15)&(lat[None,:]<65)
 volume=d['area_t'][2:-2,2:-2,None]*d['dzt'][None,None,:]*d['maskT'][2:-2,2:-2]
 temp=d[prefix+'temp'][2:-2,2:-2,:,tau]
 heat=3991.86795711963*1024*np.sum(temp*volume*north[...,None]*upper(d,d['maskT'][2:-2,2:-2]))/1e21
 section=int(np.argmin(abs(d['yu']-26)));face=d['dxt'][2:-2,None]*d['cosu'][section]*d['dzt']*d['maskV'][2:-2,section]
 flux=d[prefix+'v'][2:-2,section,:,tau]*face
 b=d[prefix+'B1_gm'][2:-2,section];flux+=np.concatenate((b[:,:1],np.diff(b,axis=-1)),axis=-1)*(d['dxt'][2:-2,None]*d['cosu'][section]*d['maskV'][2:-2,section])
 amoc=-np.sum(flux*(1-upper(d,d['maskV'][2:-2,section]))*((lon>-80)&(lon<20))[:,None])/1e6
 return np.array([heat,amoc])
checks=[]
for step in (1200,2400,3600):
 source=root/f'native-gpu-state-{step}-base.npz'
 with np.load(source) as b:
  baseline=observe(b);ad=observe(b,True);expected=next(r for r in parent['measurements'] if r['step']==step)
  checks.append(dict(name=f'NumPy/JAX primal day {step}',passed=bool(np.allclose(baseline,[expected['heat_value'],expected['amoc_value']],rtol=1e-12,atol=1e-12))))
  checks.append(dict(name=f'NumPy/JAX tangent day {step}',passed=bool(np.allclose(ad,[expected['heat_jvp'],expected['amoc_jvp']],rtol=1e-12,atol=1e-12))))
  row=dict(step=step,base=baseline.tolist(),jvp=ad.tolist(),source_snapshot=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),samples=[])
  for i,e in enumerate((1e-5,3e-6,1e-6,3e-7)):
   plus_path=root/f'native-gpu-state-{step}-plus-{i}.npz';minus_path=root/f'native-gpu-state-{step}-minus-{i}.npz'
   with np.load(plus_path) as p,np.load(minus_path) as m:
    plus,minus=observe(p),observe(m);fd=(plus-minus)/(2*e);even=(plus+minus)/2-baseline
    sample=dict(epsilon=e,plus=plus.tolist(),minus=minus.tolist(),finite_difference=fd.tolist(),midpoint_drift=even.tolist(),relative_midpoint_drift=(even/(e*np.maximum(abs(ad),1e-30))).tolist(),plus_taylor_remainder=(plus-baseline-e*ad).tolist(),minus_taylor_remainder=(minus-baseline+e*ad).tolist())
   row['samples'].append(sample)
 rows.append(row)
report=dict(status='passed' if all(c['passed'] for c in checks) else 'failed',scope='Independent NumPy evaluation of saved native GPU observations, accumulated products, and finite-update remainders; no new ocean integration.',probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),checks=checks,measurements=rows)
(root/'long-state-curvature.json').write_text(json.dumps(report,indent=2)+'\n')
print(report['status'])
for r in rows:print(r['step'],[(s['epsilon'],s['relative_midpoint_drift']) for s in r['samples']])
