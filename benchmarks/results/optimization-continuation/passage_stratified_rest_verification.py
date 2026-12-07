"""Independently reconstruct the nominal pressure failure from archived arrays."""
import hashlib
import json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent

def ref(p):
 p=Path(p).resolve(); return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 p=Path(item['path']); assert ref(p)['sha256']==item['sha256']; return p
report_path=root/'passage-stratified-rest-gpu/result.json'; report=json.loads(report_path.read_text());assert report['status']=='measured'
rows=[]
for row in report['runs']:
 with np.load(checked(row['initial'])) as a, np.load(checked(row['hydrostatic'])) as b, np.load(checked(row['endpoint'])) as endpoint:
  tau=int(a['tau']); rho=a['rho'][...,tau]; wet=a['maskT']; widths=a['dzw']; gravity=row['settings']['grav']; rho0=row['settings']['rho_0']; factor=gravity/rho0
  p=np.zeros_like(rho,dtype=np.longdouble); p[...,-1]=.5*rho[...,-1]*factor*widths[-1]*wet[...,-1]
  for k in range(rho.shape[-1]-2,-1,-1):
   p[...,k]=(p[...,k+1]+.5*widths[k]*factor*(rho[...,k+1]+rho[...,k]))*wet[...,k]
  du=-(p[3:-1,2:-2]-p[2:-2,2:-2])/a['dxu'][2:-2,None,None]/a['cost'][None,2:-2,None]*a['maskU'][2:-2,2:-2]
  dv=-(p[2:-2,3:-1]-p[2:-2,2:-2])/a['dyu'][None,2:-2,None]*a['maskV'][2:-2,2:-2]
  pressure_error=float(np.max(abs(p-b['p_hydro'])));du_error=float(np.max(abs(du-b['du'][2:-2,2:-2,:,tau])));dv_error=float(np.max(abs(dv-b['dv'][2:-2,2:-2,:,tau])))
  assert pressure_error<1e-13 and max(du_error,dv_error)<1e-16
  # Verify cell-mean density belongs to one horizontally uniform affine rho(z).
  h=a['dzt']*a['hfacT']; center=a['zw']-h/2
  analytic_temp=10+.002*center
  analytic_rho=-(1.67e-4*(analytic_temp-(283.-273.15)))*1024
  density_error=float(np.max(abs(rho-analytic_rho)*wet)); assert density_error<1e-13
  acceleration=float(max(np.max(abs(du)),np.max(abs(dv))))
  speed=max(float(np.max(abs(endpoint[n]))) for n in ('u','v','w'))
  rows.append(dict(refinement=row['refinement'],pressure_error=pressure_error,du_error=du_error,dv_error=dv_error,density_error=density_error,initial_acceleration_m_s2=acceleration,endpoint_speed_m_s=speed,rest_passes=all(s['maximum_speed_m_s']<=1e-12 and s['maximum_temperature_change_k']<=1e-12 for s in row['samples'])))
assert not rows[0]['rest_passes'] and all(x['rest_passes'] for x in rows[1:])
assert rows[0]['initial_acceleration_m_s2']>1e-8 and all(x['initial_acceleration_m_s2']==0 for x in rows[1:])
result=dict(status='passed',producer=ref(__file__),parent=ref(report_path),guard=ref(root/'passage-stratified-rest-gpu-guard.json'),reconstructions=rows,decision='Nominal pressure quadrature applied to physical partial-cell density averages creates a hydrostatic-rest defect. Whole-cell controls stay exactly at rest. This does not uniquely explain driven-flow spatial refinement, and does not validate a remedy.',production_equations_changed=False,new_model_steps=0,derivative_products=0,retained_attempts=[ref(root/'passage-stratified-rest-initial-attempt/result.json'),ref(root/'passage-stratified-rest-second-attempt/result.json')])
(root/'passage-stratified-rest-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
