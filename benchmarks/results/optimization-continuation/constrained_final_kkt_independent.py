"""Independently enumerate the two-constraint KKT multiplier projection."""
from pathlib import Path
import hashlib
import itertools
import json
import time

import numpy as np
root=Path(__file__).resolve().parent
path=root/'public-tke-terminal-constraint-resume/result.json'
report=json.loads(path.read_text())
output=root/'constrained-final-kkt-independent.json'
assert not output.exists()
assert report['completed_constrained_optimization'] and report['status']=='failed'
started=time.perf_counter()
z=np.asarray(report['metrics']['minimum_cost_controls'])
diagnostic=report['metrics']['constrained_optimizer']
gradient=np.asarray(diagnostic['constraint_gradient'])
columns=np.column_stack((gradient,-2*z))
candidates=[]
for size in range(3):
    for active in itertools.combinations(range(2),size):
        multipliers=np.zeros(2)
        if active:
            multipliers[list(active)]=np.linalg.lstsq(columns[:,active],z,rcond=None)[0]
        if np.min(multipliers)<-1e-14:
            continue
        residual=z-columns@multipliers
        candidates.append(dict(active=list(active),multipliers=multipliers.tolist(),residual=float(np.linalg.norm(residual)),vector=residual.tolist()))
best=min(candidates,key=lambda row:row['residual'])
assert np.allclose(best['multipliers'],diagnostic['multipliers'],rtol=1e-12,atol=1e-14)
assert np.isclose(best['residual'],diagnostic['stationarity_residual'],rtol=1e-12,atol=1e-14)
assert best['residual']>1e-3
slack=np.array([diagnostic['slack_sv'],1-z@z])
complementarity=np.asarray(best['multipliers'])*slack
assert np.allclose(complementarity,diagnostic['complementarity'],rtol=1e-12,atol=1e-14)
assert diagnostic['success'] and diagnostic['feasible'] and slack[0]>=-1e-5 and slack[1]>0
assert max(abs(complementarity))<1e-3
assert np.isclose(0.5*z@z,report['metrics']['minimum_scaled_cost'],rtol=1e-14)
output.write_text(json.dumps(dict(status='passed',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),parent=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()),controls=z.tolist(),active_set_candidates=candidates,best=best,slacks=slack.tolist(),complementarity=complementarity.tolist(),minimum_scaled_cost=float(0.5*z@z),target_gate_passed=True,stationarity_gate_passed=False,complementarity_gate_passed=True,new_ocean_steps=0,seconds=time.perf_counter()-started,completed_case=False,scope='Independent exhaustive active-set least-squares reconstruction of the reported two-column nonnegative KKT multiplier problem. Uses retained derivatives without certifying their finite-difference accuracy. The target is reached; stationarity still fails, so no constrained minimum is certified.'),indent=2)+'\n')
