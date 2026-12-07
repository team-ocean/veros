"""Reconstruct physical work in the finite-reservoir prerequisite."""
import hashlib,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent

def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
parent_path=root/'energy-limited-column-validation/result.json';parent=json.loads(parent_path.read_text());assert parent['status']=='passed'
validation=json.loads(checked(parent['specification']).read_text())
for item in validation['current_sources']:checked(item)
spec=json.loads(checked(validation['parent']).read_text());assert spec['original_energy_failures_retained']
assert '13 passed' in checked(parent['test_log']).read_text()
measurements=json.loads(checked(parent['measurements']).read_text());initial=np.array([[5.,35.],[7.,34.9]],dtype=np.longdouble);z=np.array([-1.5,-.5],dtype=np.longdouble)
def pe(t):
 rho=np.longdouble(1024)*(1-np.longdouble('.0002')*t[:,0]+np.longdouble('.0008')*t[:,1]);return np.longdouble('9.81')*np.sum(rho*z)
settings={'exhausted':(0,0,0,0,0),'limited':(.1,0,0,0,0),'feasible':(2,0,0,0,0),'background':(0,.2,0,0,0),'source_and_dissipation':(0,0,.2,.1,.3)};rows=[]
for row in measurements['cases']:
 energy,background,power,bgpower,rate=settings[row['label']];t=np.asarray(row['tracers'],dtype=np.longdouble);gain=float(pe(t)-pe(initial))
 np.testing.assert_allclose(t.sum(axis=0),initial.sum(axis=0),rtol=0,atol=2e-14)
 np.testing.assert_allclose(gain,row['potential_gain'],rtol=2e-9,atol=2e-11)
 balance=row['energy']+row['background_energy']+gain+row['dissipated']-energy-background-power-bgpower
 assert abs(balance)<=2e-11;assert row['energy']>=0 and row['background_energy']>=0 and row['dissipated']>=0
 total=row['turbulent_diffusivity']+row['background_diffusivity'];matrix=np.array([[1+total,-total],[-total,1+total]])
 ordinary=np.linalg.solve(matrix,np.asarray(initial,dtype=float));np.testing.assert_allclose(t,ordinary,rtol=0,atol=2e-14)
 rows.append(dict(label=row['label'],independent_PE_gain_J=gain,total_balance_residual_J=balance,nonnegative_reservoirs=True))
nominal=np.linalg.solve(np.array([[1.1,-.1],[-.1,1.1]]),np.asarray(initial,dtype=float));unfunded=float(pe(nominal.astype(np.longdouble))-pe(initial));assert unfunded>.1
np.testing.assert_allclose(np.sum(measurements['transported_energy']),.3,atol=1e-16)
result=dict(status='passed',producer=ref(__file__),parent=ref(parent_path),cases=rows,unfunded_PE_gain_if_energy_alone_clipped_J=unfunded,positive_and_exhausted_controls=True,tests=13,initial_fixture_failure_preserved=True,production_change_adopted=False,new_ocean_steps=0,decision='Coupling actual two-layer heat/salt fluxes to declared finite work reservoirs can retain nonnegative energy and close independent PE accounting. This prerequisite does not implement native multilevel turbulence, shear/eddy/wave production, energy transport or global preparation; native coupling and physical source validation remain open.')
(root/'energy-limited-column-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
