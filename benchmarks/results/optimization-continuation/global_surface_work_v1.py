"""Test whether surface buoyancy work explains the residual frozen TKE deficit."""
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

B=Path(__file__).resolve().parent
SP=B/'global-surface-work-v1-specification.json'
OUT=B/'global-surface-work-v1.json'
assert not OUT.exists()
SPEC=json.loads(SP.read_text());START=time.perf_counter()
result=dict(status='running',cases=[],new_ocean_calls=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def thomas(lower,diagonal,upper,rhs):
    """Solve the tridiagonal system independently of the prior dense solver."""
    diagonal=diagonal.copy();rhs=rhs.copy()
    for k in range(1,len(diagonal)):
        factor=lower[k-1]/diagonal[k-1]
        diagonal[k]-=factor*upper[k-1];rhs[k]-=factor*rhs[k-1]
    out=rhs.copy();out[-1]/=diagonal[-1]
    for k in range(len(diagonal)-2,-1,-1):out[k]=(rhs[k]-upper[k]*out[k+1])/diagonal[k]
    return out


def run():
    checked(SPEC['producer'])
    prior=json.loads(checked(SPEC['parent']).read_text());assert prior['status']=='verified'
    checked(prior['producer']);ps=json.loads(checked(prior['specification']).read_text())
    c=ps['physics'];crit=ps['criteria'];dt=c['dt_mom'];rho=c['rho_0']
    for case in prior['cases']:
        with np.load(checked(case['snapshots']['after']),allow_pickle=False) as z:a={n:z[n] for n in z.files}
        sl=(slice(2,-2),slice(2,-2));wet=a['maskW'][sl].astype(bool)
        nominal=a['dzw'].copy();nominal[-1]*=.5
        width=np.maximum(0,np.append(a['zt'][1:],0)[None,None,:]-np.maximum(a['zt'][None,None,:],-a['ht'][sl][...,None]))
        work=a['P_diss_v'][sl]+a['P_diss_nonlin'][sl]
        other=sum(sign*a[n][sl] for n,sign in [('K_diss_v',1),('P_diss_adv',-1),('eke_diss_iw',1),('eke_diss_tke',1),('K_diss_bot',1)])
        interior=wet.copy();interior[...,-1]=False
        funded=np.maximum(work,0);funded[...,-1]=0
        remaining=other-work+funded
        assert np.all(remaining[interior]>=0),'remaining interior source must be nonnegative'
        original=a['tke'][sl+(slice(None),int(a['tau']))]
        q_background=np.zeros_like(work);q_all=np.zeros_like(work);negative_surface_columns=0;residual_columns_with_negative_surface=0
        maximum_native_error=0.;minimum_no_surface_drain=np.inf;surface_funding=0.;clip_all=0.
        area=a['area_t'][sl]
        for i,j in np.ndindex(wet.shape[:2]):
            k=np.flatnonzero(wet[i,j])
            if not len(k):continue
            h=width[i,j,k]
            link=dt*c['alpha_tke']*.5*(a['kappaM'][i+2,j+2,k[:-1]]+a['kappaM'][i+2,j+2,k[:-1]+1])/a['dzt'][k[:-1]+1]
            diagonal=np.ones(len(k));diagonal[:-1]+=link/h[:-1];diagonal[1:]+=link/h[1:]
            lower=-link/h[1:];upper=-link/h[:-1]
            rhs=dt*(other[i,j,k]-work[i,j,k])*nominal[k]/h
            rhs[-1]+=dt*a['forc_tke_surface'][i+2,j+2]/h[-1]
            q=thomas(lower,diagonal,upper,rhs)
            expected=original[i,j,k].copy();expected[-1]-=dt*a['tke_surf_corr'][i+2,j+2]/h[-1]
            np.testing.assert_allclose(q,expected,rtol=crit['dense_solve_rtol'],atol=crit['dense_solve_atol'])
            maximum_native_error=max(maximum_native_error,float(np.max(abs(q-expected))))
            rhs_bg=rhs+dt*funded[i,j,k]*nominal[k]/h
            q_bg=thomas(lower,diagonal,upper,rhs_bg)
            negative_surface_columns+=int(rhs_bg[-1]<0)
            if np.any(q_bg[:-1]<crit['original_negative_threshold']):
                assert rhs_bg[-1]<0
                residual_columns_with_negative_surface+=1
            q_bg[-1]=max(0,q_bg[-1]);q_background[i,j,k]=q_bg
            added=dt*max(0,work[i,j,-1])*nominal[-1]/h[-1]
            rhs_all=rhs_bg.copy();rhs_all[-1]+=added
            assert np.all(rhs_all>=0)
            all_=thomas(lower,diagonal,upper,rhs_all)
            minimum_no_surface_drain=min(minimum_no_surface_drain,float(all_.min()))
            surface_funding+=rho*area[i,j]*h[-1]*added
            clip_all+=rho*area[i,j]*h[-1]*max(0,-all_[-1])
            all_[-1]=max(0,all_[-1]);q_all[i,j,k]=all_
        weights=rho*area[...,None]*width*wet
        total=lambda a:float(np.sum(np.asarray(a,dtype=np.longdouble)))
        negative_bg=(q_background<crit['original_negative_threshold'])&wet
        np.testing.assert_allclose(total(np.maximum(-q_background,0)*weights),case['frozen_funded_negative_energy_J'],rtol=1e-12,atol=1.)
        assert int(negative_bg.sum())==case['frozen_funded_negative_cells']
        assert residual_columns_with_negative_surface==case['residual_negative_columns']
        negative_all=(q_all<crit['original_negative_threshold'])&wet
        result['cases'].append(dict(case=case['case'],maximum_native_reconstruction_error=maximum_native_error,
            residual_negative_cells=int(negative_bg.sum()),residual_negative_columns=case['residual_negative_columns'],
            residual_columns_with_negative_surface_rhs=residual_columns_with_negative_surface,
            negative_net_surface_source_columns=negative_surface_columns,
            remaining_interior_sources_nonnegative=True,
            additional_consuming_surface_work_J=surface_funding,
            funded_interior_and_surface_negative_cells=int(negative_all.sum()),
            minimum_before_any_surface_clipping=minimum_no_surface_drain,
            funded_interior_and_surface_clipping_input_J=clip_all))
    result['surface_drain_explains_residual_frozen_deficits']=all(c['remaining_interior_sources_nonnegative'] and c['residual_negative_columns']==c['residual_columns_with_negative_surface_rhs'] and c['funded_interior_and_surface_negative_cells']==0 and c['minimum_before_any_surface_clipping']>=0 and c['funded_interior_and_surface_clipping_input_J']==0 for c in result['cases'])
    assert result['surface_drain_explains_residual_frozen_deficits']
    result['status']='verified'


try:
    run()
except Exception:
    result['status']='failed';result['error']=traceback.format_exc()
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,
        scope='Frozen saved-step source attribution only. Externally funding diagnosed consuming work is an algebraic test, not an ocean trajectory or a physical choice of reservoir. Nonlinear EOS finite PE recovery and surface energy interpretation remain open.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
if result['status']!='verified':raise SystemExit(1)
