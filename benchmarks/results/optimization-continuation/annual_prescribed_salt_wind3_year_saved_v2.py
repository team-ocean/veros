"""Independent full-year wind response comparison at one original radius."""
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.linalg import solve_triangular

B=Path(__file__).resolve().parent;SP=B/'annual-prescribed-salt-wind3-year-saved-v2-specification.json';S=json.loads(SP.read_text())
OUT=B/'annual-prescribed-salt-wind3-year-saved-v2.json';assert not OUT.exists()
LD=np.longdouble;START=time.perf_counter()
report=dict(status='running',model_calls=0,AD_calls=0,GPU_calls=0,groups=[],branches={})
def ref(p):
    p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):
    p=Path(i['path']);assert ref(p)==i,str(p);return p
def load(i):
    with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def norm(v):return np.sqrt(np.sum(v*v,dtype=LD))
def whiten(v):
    rhs=v[:,:60].reshape(180);x=np.zeros(180,dtype=LD)
    for i in range(180):x[i]=(rhs[i]-np.sum(chol[i,:i]*x[:i],dtype=LD))/chol[i,i]
    residual=chol@x-rhs;scale=abs(chol)@abs(x)+abs(rhs)
    assert np.all(abs(residual)<=128*np.finfo(LD).eps*np.maximum(scale,np.finfo(LD).tiny))
    alternate=solve_triangular(np.asarray(chol,dtype=float),np.asarray(rhs,dtype=float),lower=True)
    assert np.allclose(x,alternate,rtol=1e-12,atol=1e-14)
    return x
try:
    native=json.loads(checked(S['native']).read_text());nv=json.loads(checked(S['native_verification']).read_text());baseproof=json.loads(checked(S['baseline']).read_text());first=json.loads(checked(S['first_window']).read_text())
    assert native['status']=='measured_native_annual' and nv['status']=='verified_native_evidence' and baseproof['status']=='verified_baseline'
    assert first['status']=='verified_first_window' and first['all_five_groups_pass']
    base=load(baseproof['reference_window_values'])['values'];assert base.shape==(3,64) and base.dtype==np.dtype(LD)
    products=load(native['products']);jac=products['jacobian'];assert jac.shape==(3,64,3)
    assert np.allclose(base,products['values'],rtol=1e-10,atol=1e-9)
    chol=load(native['uncertainty'])['cholesky'].astype(LD);assert chol.shape==(180,180) and not np.any(np.triu(chol,1)) and np.all(np.diag(chol)>0)
    values=[]
    for pair,sign in zip(S['paths'],(1,-1)):
        frames=[];counts={n:0 for n in ('cooling','capacity_limited','empty_capacity','old_ice','eligible','convection')};prefix=None
        for segment,expected_status,expected_count in zip(pair,('verified_prefix','verified_continuation'),(120,240)):
            p=json.loads(checked(segment['parent']).read_text());a=json.loads(checked(segment['verification']).read_text())
            assert p['status']=='measured' and p['native_calls_completed']==expected_count
            assert a['status']==expected_status and a['parent']==segment['parent'] and a['verified_through_day']==(120 if expected_count==120 else 360)
            c=p['controlled_input'];assert c in native['FD_inputs'] and c['control']==2 and c['epsilon']==3e-6 and c['sign']==sign
            obs=load(p['observations'])['values'];assert obs.dtype==np.dtype(LD) and obs.shape==(expected_count,64)
            if prefix is None:
                frames.append(obs[119]);prefix=p
            else:
                assert p['resume_input']==prefix['final_checkpoint'] and p['controlled_input']==prefix['controlled_input'] and p['parameters']==prefix['parameters']
                frames.extend((obs[119],obs[239]))
            for n in counts:counts[n]+=a['branch_differences'][n]
        values.append(np.stack(frames));report['branches']['plus' if sign==1 else 'minus']=counts
    epsilon=LD('0.000003');rawcentral=(values[0]-values[1])/(2*epsilon)
    target=whiten(jac[:,:,2].astype(LD));actual=whiten(rawcentral)
    for window in range(3):
        for group in range(5):
            if group<4:
                sl=slice(60*window+15*group,60*window+15*(group+1));t=target[sl];v=actual[sl]
            else:t=jac[window,60:64,2].astype(LD);v=rawcentral[window,60:64]
            size=norm(t);error=norm(v-t);limit=LD('1e-8')+LD('.002')*size
            row=dict(day=(window+1)*120,group=group,kind='whitened_profile' if group<4 else 'separate_scalar',native_norm=float(size),reference_error=float(error),limit=float(limit),budget_fraction=float(error/limit),passed=bool(error<=limit));report['groups'].append(row)
            if window==0:
                old=first['groups'][group]
                assert old['passed']==row['passed'] and abs(old['reference_error']-row['reference_error'])<=1e-14*(1+size)
    rp=whiten(values[0]-base)-epsilon*target;rm=whiten(values[1]-base)+epsilon*target
    p=B/'annual-prescribed-salt-wind3-year-reference-values-v2.npz';assert not p.exists();np.savez_compressed(p,plus=values[0],minus=values[1],baseline=base,central=rawcentral,days=np.array([120,240,360]),epsilon=np.array(epsilon))
    report.update(status='verified_one_radius',specification=ref(SP),producer=ref(__file__),all_fifteen_groups_pass=all(x['passed'] for x in report['groups']),epsilon=float(epsilon),verified_days=[120,240,360],reference_values=ref(p),
                  one_radius_Taylor_profile_remainders=[str(norm(rp)),str(norm(rm))],
                  neutral_branch_identity_verified=False,two_radius_Taylor_verified=None,fitting_admitted=False,
                  branch_scope='Six captured source/convection predicates versus native baseline on owned support; independent ordinary baseline has the same captured bits. Full neutral branch identity remains unverified. No original-case branch promotion.',
                  scope='Independent ordinary central difference versus the saved native column for wind only at one original radius. All twelve original profile groups use the unchanged complete 180x180 covariance; three four-feature scalar groups remain separate. Taylor remainders at this radius are diagnostics only. All other controls, original second radius, full-objective reverse and useful finite changes remain required. No model, physics or inference adoption.',
                  next_action='If every group passes, compute the original ±1e-6 wind pair and evaluate the unchanged two-radius annual group and Taylor criteria. Otherwise localize the first failed window before further integration.')
except Exception as error:report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({n:report.get(n) for n in ('status','all_fifteen_groups_pass','groups','one_radius_Taylor_profile_remainders','seconds','error')}),flush=True)
if report['status']!='verified_one_radius':raise SystemExit(1)
