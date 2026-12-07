"""Isolate source timing against an exact frozen-coefficient energy equation."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT=Path(__file__).resolve().parent
SP=ROOT/'native-finite-energy-coupled-shear-clock-v1-specification.json'
OUT=ROOT/'native-finite-energy-coupled-shear-clock-v1.json'
assert not OUT.exists();START=time.perf_counter();LD=np.longdouble

def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])

spec=json.loads(SP.read_text());proof=json.loads(checked(spec['verification']).read_text())
assert proof['status']=='verified' and not proof['temporal_gates']['passed']
parent=json.loads(checked(spec['primal']).read_text());case=next(r for r in parent['cases'] if r['label']=='predicted_shear')
with np.load(checked(case['initial'])) as saved:a={n:saved[n] for n in saved.files}
with np.load(checked(case['endpoint'])) as saved:b={n:saved[n] for n in saved.files}
with np.load(checked(case['credited_source'])) as saved:source=saved['rate'][2:4,2:4].astype(LD)
t0,t1=int(a['tau']),int(b['tau']);dt=LD(case['settings']['dt_tracer']);rho=LD(case['settings']['rho_0'])
E=a['tke'][2:4,2:4,:,t0].astype(LD);actual=b['tke'][2:4,2:4,:,t1].astype(LD)
T,S=b['temp'][2:4,2:4,:,t1].astype(LD),b['salt'][2:4,2:4,:,t1].astype(LD)
N=LD(case['settings']['grav'])*LD(1024)/rho*(LD('0.000167')*np.diff(T,axis=-1)-LD('0.00078')*np.diff(S,axis=-1))/a['dzw'][:-1].astype(LD)
k=(b['kappaM'][2:4,2:4]/b['Prandtlnumber'][2:4,2:4]).astype(LD)
gamma=LD(case['settings']['c_eps'])*b['sqrttke'][2:4,2:4].astype(LD)/b['mxl'][2:4,2:4].astype(LD)
rate=np.zeros_like(E);rate[...,:-1]=k[...,:-1]*N/E[...,:-1]
q=dt*(gamma+rate);r=dt*source/E
assert np.all(q>0) and np.all(r>=0)
phi=-np.expm1(-q)/q;psi=(q+np.expm1(-q))/(q*q)
# Exact solution and integrated mean for dE/dt=P-(gamma+b)*E.
mean_factor=phi+r*psi
exact=E*np.exp(-q)+dt*source*phi
mix=dt*rate*E*mean_factor;heat=dt*gamma*E*mean_factor
exact_residual=E+dt*source-exact-mix-heat
assert np.max(abs(exact_residual))/np.max(E+dt*source)<=500*np.finfo(float).eps
# Reconstruct the current production-first convention using exactly the same inputs.
available=E+dt*source;q_native=dt*(gamma+rate/(1+r));f_native=-np.expm1(-q_native)/q_native
current=available*np.exp(-q_native)
assert np.allclose(current,actual,rtol=1e-11,atol=0)
assert np.allclose(f_native[...,:-1],b['kappaH'][2:4,2:4,:-1]/k[...,:-1],rtol=1e-10,atol=1e-12)
width=a['dzw'].astype(LD).copy();width[-1]/=2
weight=rho*a['area_t'][2:4,2:4,None].astype(LD)*width*a['maskW'][2:4,2:4]
bank=np.sum(E*weight,dtype=LD)
current_work=dt*rate*E*f_native;current_heat=dt*gamma*available*f_native
biases=dict(remaining_bank_J=np.sum((current-exact)*weight,dtype=LD),mixing_work_J=np.sum((current_work-mix)*weight,dtype=LD),heat_J=np.sum((current_heat-heat)*weight,dtype=LD))
relative=float(np.max(abs(current-exact)/(E+dt*source)))
assert relative>1000*np.finfo(float).eps
result=dict(status='measured',producer=ref(__file__),specification=ref(SP),verification=spec['verification'],primal=spec['primal'],
            new_model_steps=0,AD_calls=0,initial_bank_J=float(bank),
            current_minus_exact_frozen_J={n:float(v) for n,v in biases.items()},
            current_minus_exact_initial_bank_fraction={n:float(v/bank) for n,v in biases.items()},
            maximum_relative_local_bank_difference=relative,
            actual_factor_one_column=[float(x) for x in f_native[0,0,:-1]],
            exact_continuous_production_mean_factor_one_column=[float(x) for x in mean_factor[0,0,:-1]],
            continuous_mean_factor_above_incoming_nominal_count=int(np.count_nonzero(mean_factor[...,:-1]>1)),
            exact_energy_relative_residual=float(np.max(abs(exact_residual))/np.max(E+dt*source)),
            scope='Frozen actual shear source, incoming viscosity/dissipation and updated buoyancy from one saved native step. This independently isolates local source-placement error; it is not an alternative native trajectory or a global cause decomposition. The exact mean factor uses incoming-energy normalization and can exceed1under production; it must not be silently substituted into the original sink-only factor criterion.',
            decision='Source-placement discrepancy is resolved. Before another hour or finer level, formulate and verify the exact constant-production mean-energy rule as a separately versioned scalar/column policy, preserving old failed gates. Full native momentum feedback and unchanged time-refinement gates remain required after any reformulation.',seconds=time.perf_counter()-START)
OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({n:result[n] for n in ('status','current_minus_exact_initial_bank_fraction','actual_factor_one_column','exact_continuous_production_mean_factor_one_column','seconds')}))
