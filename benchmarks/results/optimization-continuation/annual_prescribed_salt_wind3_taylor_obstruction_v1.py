"""Verify the fixed-radius Taylor obstruction and decompose its saved remainder."""
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.linalg import solve_triangular

B=Path(__file__).resolve().parent;SP=B/'annual-prescribed-salt-wind3-taylor-obstruction-v1-specification.json';S=json.loads(SP.read_text())
OUT=B/'annual-prescribed-salt-wind3-taylor-obstruction-v1.json';assert not OUT.exists();LD=np.longdouble;START=time.perf_counter()
report=dict(status='running',model_calls=0,AD_calls=0,GPU_calls=0)
def ref(p):
    p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):
    p=Path(i['path']);assert ref(p)==i;return p
def load(i):
    with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def norm(v):return np.sqrt(np.sum(v*v,dtype=LD))
def whiten(v):
    rhs=v[:,:60].reshape(180);out=np.empty(180,dtype=LD)
    for i in range(180):out[i]=(rhs[i]-np.dot(chol[i,:i],out[:i]))/chol[i,i]
    alternate=solve_triangular(np.asarray(chol,dtype=float),np.asarray(rhs,dtype=float),lower=True)
    assert np.allclose(out,alternate,rtol=1e-12,atol=1e-14)
    residual=chol@out-rhs;scale=abs(chol)@abs(out)+abs(rhs)
    assert np.all(abs(residual)<=128*np.finfo(LD).eps*np.maximum(scale,np.finfo(LD).tiny))
    return out
try:
    comparison=json.loads(checked(S['comparison']).read_text());assert comparison['status']=='verified_one_radius' and comparison['all_fifteen_groups_pass']
    native=json.loads(checked(S['native']).read_text());spec=json.loads(checked(native['specification']).read_text())
    assert spec['FD_scales']==[3e-6,1e-6] and spec['criteria']['Taylor_floor']==1e-10 and spec['criteria']['minimum_Taylor_order']==1.7
    original_rule=checked(S['original_rule']).read_text()
    assert "order=None if min(first['remainder_norm'],last['remainder_norm'])<=1e-10 else float(np.log(first['remainder_norm']/last['remainder_norm'])/np.log(3.))" in original_rule
    assert "taylor=(order is not None and order>=1.7) or max(x['remainder_norm'] for x in samples)<=1e-10" in original_rule
    values=load(comparison['reference_values']);plus,minus,base=(values[n] for n in ('plus','minus','baseline'))
    assert all(x.dtype==np.dtype(LD) and x.shape==(3,64) for x in (plus,minus,base))
    jac=load(native['products'])['jacobian'][:,:,2].astype(LD);chol=load(native['uncertainty'])['cholesky'].astype(LD)
    assert chol.shape==(180,180) and not np.any(np.triu(chol,1)) and np.all(np.diag(chol)>0)
    e=LD('0.000003');target=whiten(jac);dp=whiten(plus-base);dm=whiten(minus-base);rp=dp-e*target;rm=dm+e*target
    even=(dp+dm)/2;odd=(dp-dm)/2-e*target
    assert np.allclose(rp,even+odd,rtol=1e-12,atol=1e-24) and np.allclose(rm,even-odd,rtol=1e-12,atol=1e-24)
    measured=max(norm(rp),norm(rm));declared=max(LD(x) for x in comparison['one_radius_Taylor_profile_remainders'])
    assert abs(measured-declared)<=LD('1e-12')*declared
    floor=LD('1e-10');order=LD('1.7');ratio=LD(3);upper=floor*ratio**order
    maximum_order_above_floor=np.log(measured/floor)/np.log(ratio)
    obstruction=bool(floor<measured<upper and maximum_order_above_floor<order)
    groups=[]
    for i in range(12):
        sl=slice(15*i,15*(i+1));groups.append(dict(day=120*(i//4+1),profile_group=i%4,even_norm=float(norm(even[sl])),odd_norm=float(norm(odd[sl])),plus_remainder_norm=float(norm(rp[sl])),minus_remainder_norm=float(norm(rm[sl])),even_squared_fraction=float(np.sum(even[sl]**2,dtype=LD)/np.sum(even**2,dtype=LD))))
    largest=max(groups,key=lambda x:x['even_norm'])
    assert norm(odd)<=e*LD('1e-6') and norm(even)>norm(odd)
    report.update(status='verified_obstruction' if obstruction else 'verified_no_obstruction',producer=ref(__file__),specification=ref(SP),comparison=S['comparison'],
                  fixed_radius=3e-6,second_radius=1e-6,first_radius_remainder=str(measured),floor=str(floor),minimum_order=float(order),excluded_first_radius_interval=[str(floor),str(upper)],supremum_order_when_second_remainder_above_floor=str(maximum_order_above_floor),
                  no_second_radius_remainder_can_pass=obstruction,
                  proof='For any nonnegative second remainder R1: if R1 <= F, the order is undefined under the unchanged rule and max(R0,R1) > F, so it fails. If R1 > F, the order log(R0/R1)/log(3) is less than log(R0/F)/log(3), already below 1.7, so it fails. These two cases exhaust all finite nonnegative R1. Nonfinite results are inadmissible.',
                  decomposition=dict(even_response_norm=str(norm(even)),odd_derivative_mismatch_norm=str(norm(odd)),odd_over_even=str(norm(odd)/norm(even)),group_contributions=groups,largest_even_group=largest,
                                     interpretation='At this fixed symmetric radius, the even response dominates the first-order remainder. The odd component measures central-difference disagreement with the native column. This does not establish asymptotic quadratic scaling or identify a physical stage.'),
                  two_radius_Taylor_admissible=False if obstruction else None,fitting_admitted=False,
                  next_action='Do not run the second wind radius for admission: it cannot change the Taylor decision. Preserve the failed unchanged gate. Use the retained day/window fields to localize the dominant even response or park this response with an explicit reopening condition; any changed response/source or criterion is a separate experiment.')
except Exception as error:report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({n:report.get(n) for n in ('status','first_radius_remainder','supremum_order_when_second_remainder_above_floor','no_second_radius_remainder_can_pass','decomposition','error')}),flush=True)
if report['status']=='failed':raise SystemExit(1)
