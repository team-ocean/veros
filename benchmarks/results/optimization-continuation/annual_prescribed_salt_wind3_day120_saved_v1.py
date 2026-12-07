"""Compare independent ordinary wind paths with the native first-window column."""
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.linalg import solve_triangular

B=Path(__file__).resolve().parent
SP=B/'annual-prescribed-salt-wind3-day120-saved-v1-specification.json'
S=json.loads(SP.read_text());OUT=B/'annual-prescribed-salt-wind3-day120-saved-v1.json'
assert not OUT.exists()
LD=np.longdouble;START=time.perf_counter()
result=dict(status='running',model_calls=0,AD_calls=0,GPU_calls=0,groups=[])

def checked(i):
    p=Path(i['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==i['sha256'],str(p);return p

def load(i):
    with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}

def norm(v):
    return np.sqrt(np.sum(v*v,dtype=LD))

def whiten(v):
    out=np.asarray(v,dtype=LD).copy()
    for i in range(60):out[i]=(v[i]-np.sum(chol[i,:i]*out[:i],dtype=LD))/chol[i,i]
    residual=chol@out[:60]-v[:60]
    scale=abs(chol)@abs(out[:60])+abs(v[:60])
    assert np.all(abs(residual)<=128*np.finfo(LD).eps*np.maximum(scale,np.finfo(LD).tiny))
    alternate=solve_triangular(np.asarray(chol,dtype=float),np.asarray(v[:60],dtype=float),lower=True)
    assert np.allclose(out[:60],alternate,rtol=1e-12,atol=1e-14)
    return out

try:
    native=json.loads(checked(S['native']).read_text());nv=json.loads(checked(S['native_verification']).read_text())
    assert native['status']=='measured_native_annual' and nv['status']=='verified_native_evidence'
    baseline=json.loads(checked(S['baseline']).read_text());assert baseline['status']=='verified_baseline'
    baseline_values=load(baseline['reference_window_values'])['values'];assert baseline_values.dtype==np.dtype(LD)
    products=load(native['products']);jac=products['jacobian'];assert jac.shape==(3,64,3)
    chol=load(native['uncertainty'])['cholesky'][:60,:60].astype(LD)
    assert chol.shape==(60,60) and np.all(np.diag(chol)>0) and not np.any(np.triu(chol,1))
    values=[];paths=[];audits=[]
    for item,proof,sign in zip(S['parents'],S['verifications'],(1,-1)):
        p=json.loads(checked(item).read_text());a=json.loads(checked(proof).read_text())
        assert p['status']=='measured' and p['native_calls_completed']==120
        assert a['status']=='verified_prefix' and a['parent']==item and a['verified_through_day']==120
        c=p['controlled_input'];assert c in native['FD_inputs'] and c['control']==2 and c['epsilon']==3e-6 and c['sign']==sign
        obs=load(p['observations'])['values'];assert obs.dtype==np.dtype(LD) and obs.shape==(120,64)
        values.append(obs[-1]);paths.append(item);audits.append(proof)
    epsilon=LD('0.000003')
    central=whiten((values[0]-values[1])/(2*epsilon));target=whiten(jac[0,:,2].astype(LD))
    for i in range(5):
        sl=slice(15*i,15*(i+1)) if i<4 else slice(60,64)
        size=norm(target[sl]);error=norm(central[sl]-target[sl]);limit=LD('1e-8')+LD('.002')*size
        result['groups'].append(dict(group=i,kind='whitened_profile' if i<4 else 'separate_scalar',native_norm=float(size),reference_error=float(error),limit=float(limit),budget_fraction=float(error/limit),passed=bool(error<=limit)))
    plus_residual=whiten(values[0]-baseline_values[0])-epsilon*target
    minus_residual=whiten(values[1]-baseline_values[0])+epsilon*target
    result.update(status='verified_first_window',specification=S,parents=paths,verifications=audits,epsilon=float(epsilon),day=120,control='wind_mean',all_five_groups_pass=all(x['passed'] for x in result['groups']),
                  one_radius_Taylor_profile_remainders=[str(norm(plus_residual[:60])),str(norm(minus_residual[:60]))],
                  scope='Independent ordinary central difference at one original radius and first observation window only. Subtraction and whitening preserve 63-mantissa-bit arithmetic; original covariance and group budgets unchanged. Four scalar features remain separate and unwhitened. One-radius remainders are diagnostics and cannot decide the original two-radius Taylor gate. No all-year derivative, original branch, full neutral identity, physical-source or fitting acceptance.',
                  next_action='Continue these exact day-120 checkpoints toward the remaining annual windows only if every first-window group passes; otherwise localize the failed group before extending.')
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','all_five_groups_pass','groups','seconds','error')}),flush=True)
if result['status']!='verified_first_window':raise SystemExit(1)
