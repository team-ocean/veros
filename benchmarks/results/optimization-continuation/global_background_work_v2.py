"""Separate saved global background work from residual zero-TKE funding needs."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np

B=Path(__file__).resolve().parent
SP=B/'global-background-work-v2-specification.json'
OUT=B/'global-background-work-v2.json'
assert not OUT.exists()
SPEC=json.loads(SP.read_text())
START=time.perf_counter()
result=dict(status='running',cases=[],new_ocean_calls=0,AD_calls=0,repair='Surface forcing and clipping inventory sums use owned wet surface support; V1 incorrectly included land forcing. All scientific criteria and inputs unchanged.')


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def load(item):
    with np.load(checked(item),allow_pickle=False) as z:
        return {n:z[n] for n in z.files}


def run():
    checked(SPEC['producer'])
    raw=json.loads(checked(SPEC['inputs']['raw']).read_text())
    prior=json.loads(checked(SPEC['inputs']['sign_verification']).read_text())
    assert prior['status']=='passed' and raw['status']=='measured'
    assert SPEC['inputs']['snapshots']==raw['snapshots']
    with zipfile.ZipFile(checked(SPEC['inputs']['archive'])) as z:
        sources={n:z.read(n) for n in z.namelist()}
    assert {n:hashlib.sha256(s).hexdigest() for n,s in sources.items()}==raw['provenance']['source_sha256']
    # Read literal setup assignments from the archived setup, not current defaults.
    tree=ast.parse(sources['veros/setups/global_4deg/global_4deg.py'])
    assignments={}
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant):
            for target in node.targets:
                if isinstance(target,ast.Attribute) and isinstance(target.value,ast.Name) and target.value.id=='settings':
                    assignments[target.attr]=node.value.value
    for n in ('c_k','c_eps','alpha_tke','kappaH_min','kappaM_min','eq_of_state_type'):
        assert assignments[n]==SPEC['physics'][n],n
    assert assignments['enable_kappaH_profile'] and assignments['enable_eke'] and not assignments['enable_idemix']
    defaults={}
    for node in ast.walk(ast.parse(sources['veros/settings.py'])):
        if isinstance(node,ast.Dict):
            for key,value in zip(node.keys,node.values):
                if isinstance(key,ast.Constant) and isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id=='Setting':
                    if isinstance(value.args[0],ast.Constant):defaults[key.value]=value.args[0].value
    c=SPEC['physics'];crit=SPEC['criteria'];dt=c['dt_mom'];rho=c['rho_0'];g=c['grav']
    for n in ('rho_0','grav','kappaM_max'):assert assignments.get(n,defaults[n])==c[n],n
    assert assignments['dt_mom']==dt
    assert defaults['enable_conserve_energy'] and not defaults['enable_store_cabbeling_heat']
    for case in ('midpoint_partial_cells','full_cell_limit'):
        pair={s:next(r for r in raw['snapshots'] if Path(r['path']).name==f'{case}-tke-day-1-{s}.npz') for s in ('before','after')}
        old,current=load(pair['before']),load(pair['after'])
        sl=(slice(2,-2),slice(2,-2));wet=current['maskW'][sl].astype(bool)
        before=old['tke'][sl+(slice(None),int(old['tau']))]
        after=current['tke'][sl+(slice(None),int(current['tau']))]
        assert np.all(before[wet]==0) and np.all(current['sqrttke'][sl][wet]==0)
        assert np.all(current['dtke'][sl][wet]==0) and np.all(old['dtke'][sl][wet]==0)
        nominal=current['dzw'].copy();nominal[-1]*=.5
        width=np.maximum(0,np.append(current['zt'][1:],0)[None,None,:]-np.maximum(current['zt'][None,None,:],-current['ht'][sl][...,None]))
        assert np.all(width[wet]>0)
        km_turb=np.minimum(c['kappaM_max'],c['c_k']*current['mxl'][sl]*current['sqrttke'][sl])
        kh_turb=km_turb/current['Prandtlnumber'][sl]
        profile=(.8+1.05/np.pi*np.arctan((-current['zw']-2500)/222.2))*1e-4
        kh_expected=np.maximum(np.maximum(c['kappaH_min'],kh_turb),profile)
        kh=current['kappaH'][sl]
        np.testing.assert_allclose(kh[wet],kh_expected[wet],rtol=crit['diagnostic_rtol'],atol=crit['diagnostic_atol'])
        np.testing.assert_allclose(current['kappaM'][sl][wet],np.maximum(c['kappaM_min'],km_turb)[wet],rtol=crit['diagnostic_rtol'],atol=crit['diagnostic_atol'])
        assert np.all(kh_turb[wet]==0)
        tau=int(current['tau']);t=current['temp'][sl+(slice(None),tau)];s=current['salt'][sl+(slice(None),tau)]
        it=current['int_drhodT'][sl+(slice(None),tau)];is_=current['int_drhodS'][sl+(slice(None),tau)]
        dw=current['dzw']
        work=np.zeros_like(kh)
        work[...,:-1]=-g/rho*kh[...,:-1]*((it[...,:-1]-it[...,1:])*(t[...,1:]-t[...,:-1])+(is_[...,:-1]-is_[...,1:])*(s[...,1:]-s[...,:-1]))/dw[:-1]**2*wet[...,:-1]
        work[...,-1]=-g/rho*2/dw[-1]*(it[...,-1]*current['forc_temp_surface'][sl]+is_[...,-1]*current['forc_salt_surface'][sl])*wet[...,-1]
        stored=current['P_diss_v'][sl]+current['P_diss_nonlin'][sl]
        np.testing.assert_allclose(work[wet],stored[wet],rtol=crit['diagnostic_rtol'],atol=crit['diagnostic_atol'])
        linear=kh[...,:-1]*current['Nsqr'][sl+(slice(None,-1),tau)]
        np.testing.assert_allclose(current['P_diss_v'][sl][...,:-1][wet[...,:-1]],linear[wet[...,:-1]],rtol=crit['diagnostic_rtol'],atol=crit['diagnostic_atol'])
        assert np.all(current['P_diss_nonlin'][sl][...,-1]==0)
        share=np.divide(kh-kh_turb,kh,out=np.zeros_like(kh),where=kh>0)
        funded=np.maximum(work,0)*share;funded[...,-1]=0
        forcing=sum(sign*current[n][sl] for n,sign in [('K_diss_v',1),('P_diss_v',-1),('P_diss_adv',-1),('P_diss_nonlin',-1),('eke_diss_iw',1),('eke_diss_tke',1),('K_diss_bot',1)])
        reproduced=np.zeros_like(after);counter=np.zeros_like(after);surface_injection=0.;maximum_error=0.;matrix_residual=0.
        for i,j in np.ndindex(wet.shape[:2]):
            if not wet[i,j].any():continue
            k=np.flatnonzero(wet[i,j]);assert np.array_equal(k,np.arange(k[0],wet.shape[-1]))
            h=width[i,j,k];nz=len(k);matrix=np.eye(nz)
            links=dt*c['alpha_tke']*.5*(current['kappaM'][i+2,j+2,k[:-1]]+current['kappaM'][i+2,j+2,k[:-1]+1])/current['dzt'][k[:-1]+1]
            for l,link in enumerate(links):
                matrix[l,l]+=link/h[l];matrix[l,l+1]-=link/h[l]
                matrix[l+1,l+1]+=link/h[l+1];matrix[l+1,l]-=link/h[l+1]
            rhs=dt*forcing[i,j,k]*nominal[k]/h
            rhs[-1]+=dt*current['forc_tke_surface'][i+2,j+2]/h[-1]
            q=np.linalg.solve(matrix,rhs)
            actual=after[i,j,k].copy();actual[-1]-=dt*current['tke_surf_corr'][i+2,j+2]/h[-1]
            np.testing.assert_allclose(q,actual,rtol=crit['dense_solve_rtol'],atol=crit['dense_solve_atol'])
            maximum_error=max(maximum_error,float(np.max(abs(q-actual))))
            rhs_funded=rhs+dt*funded[i,j,k]*nominal[k]/h
            q_funded=np.linalg.solve(matrix,rhs_funded)
            matrix_residual=max(matrix_residual,float(np.max(abs(matrix@q_funded-rhs_funded))))
            # Apply the existing surface-only clipping for this algebraic diagnostic.
            surface_injection+=rho*current['area_t'][i+2,j+2]*max(0,-q_funded[-1])*h[-1]
            q[-1]=max(0,q[-1]);q_funded[-1]=max(0,q_funded[-1])
            reproduced[i,j,k]=q;counter[i,j,k]=q_funded
        area=current['area_t'][sl][...,None]
        weights=rho*area*nominal*wet
        actual_weights=rho*area*width*wet
        total=lambda a:float(np.sum(np.asarray(a,dtype=np.longdouble)))
        energy=lambda a:total(a*actual_weights)
        rhs_energy=dt*total(forcing*weights)+dt*rho*total(current['area_t'][sl]*current['forc_tke_surface'][sl]*wet[...,-1])
        clip_energy=dt*rho*total(current['area_t'][sl]*current['tke_surf_corr'][sl]*wet[...,-1])
        original_residual=energy(after)-rhs_energy-clip_energy
        funded_energy=dt*total(funded*weights)
        counter_residual=energy(counter)-rhs_energy-funded_energy-surface_injection
        budget=crit['discrete_budget_eps_multiplier']*np.finfo(float).eps*max(1,dt*total(abs(forcing)*weights)+abs(clip_energy)+abs(rhs_energy)+funded_energy+surface_injection)
        assert abs(original_residual)<=budget and abs(counter_residual)<=budget
        threshold=crit['original_negative_threshold'];bad=(counter<threshold)&wet
        locations=np.argwhere(bad)
        worst=np.unravel_index(np.argmin(np.where(wet,counter,np.inf)),counter.shape)
        interior=wet.copy();interior[...,-1]=False
        entry=dict(case=case,snapshots=pair,owned_wet_cells=int(wet.sum()),owned_wet_columns=int(wet.any(-1).sum()),
            incoming_TKE_exactly_zero=True,interior_prescribed_diffusivity_fraction=1.,
            maximum_native_column_reconstruction_error=maximum_error,maximum_counterfactual_matrix_residual=matrix_residual,
            original_negative_cells=int(((after<threshold)&wet).sum()),
            original_negative_energy_J=energy(np.maximum(-after,0)),
            original_surface_clipping_input_J=clip_energy,
            consuming_interior_background_work_J=funded_energy,
            interior_signed_work_J=dt*total(work*weights*interior),
            interior_linear_signed_work_J=dt*total(current['P_diss_v'][sl]*weights*interior),
            interior_nonlinear_signed_work_J=dt*total(current['P_diss_nonlin'][sl]*weights*interior),
            surface_signed_buoyancy_work_J=dt*total(work[...,-1]*weights[...,-1]),
            frozen_funded_negative_cells=int(bad.sum()),frozen_funded_negative_energy_J=energy(np.maximum(-counter,0)),
            frozen_funded_minimum=float(counter[worst]),frozen_funded_worst_index=list(map(int,worst)),
            frozen_funded_surface_clipping_input_J=surface_injection,
            residual_negative_columns=int(bad.any(-1).sum()),
            original_energy_residual_J=original_residual,counterfactual_energy_residual_J=counter_residual,energy_roundoff_budget_J=budget)
        if locations.size:
            i,j,k=worst;entry['worst_residual_source_terms']={n:float(current[n][i+2,j+2,k]) for n in ('P_diss_v','P_diss_nonlin','P_diss_adv','K_diss_v','eke_diss_iw','eke_diss_tke','K_diss_bot')}
            entry['worst_column_surface_buoyancy_work_J']=float(dt*work[i,j,-1]*weights[i,j,-1])
        result['cases'].append(entry)
    result['interior_background_funding_removes_all_frozen_deficits']=all(c['frozen_funded_negative_cells']==0 for c in result['cases'])
    result['status']='verified'


try:
    run()
except Exception:
    result['status']='failed';result['error']=traceback.format_exc()
finally:
    result.update(producer=ref(__file__),specification=ref(SP),seconds=time.perf_counter()-START,
        scope=SPEC['scope'],decision_rule=SPEC['decision_rule'])
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
if result['status']!='verified':raise SystemExit(1)
