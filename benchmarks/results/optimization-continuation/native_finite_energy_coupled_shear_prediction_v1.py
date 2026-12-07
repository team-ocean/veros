"""Select one shear-energy test from saved viscosity and independent columns."""
import ast
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT=Path(__file__).resolve().parent
SP=ROOT/'native-finite-energy-coupled-shear-prediction-v1-specification.json'
OUT=ROOT/'native-finite-energy-coupled-shear-prediction-v1.json'
assert not OUT.exists();START=time.perf_counter();LD=np.longdouble

def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])

spec=json.loads(SP.read_text());parent=json.loads(checked(spec['parent']).read_text())
proof=json.loads(checked(spec['solver_verification']).read_text());source=checked(proof['producer'])
scope=dict(np=np,LD=LD)
nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'matrix','solve'}]
assert len(nodes)==2
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),scope)
with np.load(checked(parent['initial'])) as saved:a={n:saved[n] for n in saved.files}
with np.load(checked(parent['endpoint'])) as saved:b={n:saved[n] for n in saved.files}
dt=LD(parent['settings']['dt_tracer']);h=a['dzt'].astype(LD);d=a['dzw'].astype(LD)
center=np.sum(a['zt'].astype(LD)*h)/np.sum(h);unit_u=(a['zt'].astype(LD)-center)/100
viscosity=b['kappaM'][2,2].astype(LD)
assert np.all(b['kappaM'][2:4,2:4]==b['kappaM'][2,2]) and parent['settings']['Prandtl_tke0']==1.
unit_new=scope['solve'](scope['matrix'](viscosity,h,d,dt),unit_u)
width=d.copy();width[-1]/=2;area=a['area_t'][2:4,2:4,None].astype(LD);rho=LD(parent['settings']['rho_0'])
volume=rho*area*width*a['maskW'][2:4,2:4]
unit_source=np.zeros_like(viscosity);unit_source[:-1]=dt*viscosity[:-1]*(np.diff(unit_new)/d[:-1])**2
bank=np.sum(a['tke'][2:4,2:4,:,int(a['tau'])].astype(LD)*volume,dtype=LD)
work=np.sum(unit_source*volume,dtype=LD)
amplitude=np.sqrt(LD(spec['target_initial_bank_fraction'])*bank/work)
ke_old=np.sum(LD('.5')*unit_u**2*h*area*rho,dtype=LD);ke_new=np.sum(LD('.5')*unit_new**2*h*area*rho,dtype=LD)
be_heat=np.sum(LD('.5')*(unit_new-unit_u)**2*h*area*rho,dtype=LD)
error=abs(ke_old-ke_new-work-be_heat)
assert work>0 and be_heat>=0 and error<=LD('1e-12')*work
speed=amplitude*np.max(abs(unit_u));cfl=speed*dt/LD(a['dxt'][2])
assert cfl<.5
result=dict(status='measured',producer=ref(__file__),specification=ref(SP),parent=spec['parent'],
            new_model_steps=0,AD_calls=0,unit_shear_work_J=float(work),initial_bank_J=float(bank),
            target_initial_bank_fraction=spec['target_initial_bank_fraction'],predicted_shear_amplitude=float(amplitude),
            predicted_maximum_initial_speed_m_s=float(speed),predicted_momentum_CFL=float(cfl),
            unit_momentum_budget_error_J=float(error),unit_numerical_BE_heat_J=float(be_heat),
            unit_source_profile_J_kg=[float(x) for x in unit_source],
            scope='Conditional fixed-viscosity homogeneous four-layer BE column prediction. Viscosity is the actual incoming-coefficient field from the saved amplified firststep. Native momentum, source interpolation and coupled shear-bank roots must be verified in a separately specified experiment.',
            decision='Use this single amplitude for an admitted smallest-case resolved-shear coupling test. Credit new-gradient physical work only; keep BE momentum damping as heat. If native momentum/source parity fails, reject this prediction before interpreting coupled mixing.',seconds=time.perf_counter()-START)
OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('status','predicted_shear_amplitude','predicted_momentum_CFL','seconds')}))
