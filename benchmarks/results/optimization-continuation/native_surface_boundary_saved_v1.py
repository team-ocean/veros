"""Independent native-column equations and boundary/internal PE accounting."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np

B=Path(__file__).resolve().parent
SP=B/'native-surface-boundary-saved-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-surface-boundary-saved-v1.json'
assert not OUT.exists()
START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,cases=[],new_native_operator_calls=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def check(condition,name):
    result['checks']+=1;assert bool(condition),name


def load(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def matrix(width,conductance,dt):
    m=np.eye(len(width))
    for k,link in enumerate(conductance):
        m[k,k]+=dt*link/width[k];m[k,k+1]-=dt*link/width[k]
        m[k+1,k+1]+=dt*link/width[k+1];m[k+1,k]-=dt*link/width[k+1]
    return m


def run():
    checked(SPEC['producer'])
    raw=json.loads(checked(SPEC['parent']).read_text());s=json.loads(checked(raw['specification']).read_text())
    checked(raw['producer']);checked(s['simulation_helper'])
    check(raw['producer']==s['producer'] and raw['status']=='measured' and raw['stage']=='complete','frozen complete producer')
    check(raw['native_operator_calls']==37 and raw['full_model_steps']==raw['AD_calls']==0 and len(raw['cases'])==6,'exact bounded operator work')
    guard=json.loads(checked(SPEC['parent_guard']).read_text())
    check('status' not in guard and 'stop_reason' not in guard and guard['resource_budget']['seconds']<=s['budget']['timeout_seconds'],'clean native resource guard')
    for item in s['native_sources']:checked(item)
    archive=Path(raw['provenance']['source_snapshot'])
    with zipfile.ZipFile(archive) as z:
        check({n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}==raw['provenance']['source_sha256'],'complete frozen source archive')
    constants={}
    eos=next(x for x in s['native_sources'] if x['path'].endswith('/density/linear_eq.py'))
    for node in ast.parse(checked(eos).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),eos['path'],'eval'),{},constants)
    rho=LD(constants['rho0']);g=LD(constants['grav']);bt=LD(constants['betaT']);bs=LD(constants['betaS'])
    settings=raw['settings'];dt=LD(s['dt_seconds']);crit=s['criteria'];eps=LD(np.finfo(float).eps)
    check(settings['eq_of_state_type']==1 and settings['dt_tracer']==settings['dt_mom']==dt and settings['alpha_tke']==s['alpha_tke'],'declared native physics')
    check(settings['enable_conserve_energy'] and not settings['enable_store_cabbeling_heat'] and not settings['enable_partial_cells'],'energy branch and flat geometry')
    check(not any(settings[n] for n in ('enable_eke','enable_idemix','enable_tke_hor_diffusion','enable_tke_superbee_advection','enable_tke_upwind_advection')),'no omitted TKE sources or transport')
    for trial,record in zip(s['trials'],raw['cases'],strict=True):
        check(all(record[n]==v for n,v in trial.items()),'declared trial')
        a,b,legacy,candidate=(load(record[n]) for n in ('initial','tracer_diagnostics','legacy_tke','interior_only_tke'))
        check(a.keys()==b.keys()==legacy.keys()==candidate.keys(),'all native variables captured')
        check(all(np.isfinite(x[n]).all() and x[n].shape==a[n].shape and x[n].dtype==a[n].dtype for x in (b,legacy,candidate) for n in a),'finite complete stage states')
        t0,t1=int(a['tau']),int(a['taup1'])
        for n in ('tau','taum1','taup1','time','itt','zt','zw','dzt','dzw','ht','kbot','maskT','maskW','area_t'):
            check(all(np.array_equal(a[n],x[n]) for x in (b,legacy,candidate)),'isolated composition fixed '+n)
        check(all(np.all(a[n]==0) for n in ('tke','u','v','sqrttke','K_diss_v','P_diss_adv','K_diss_bot')),'empty unsheared source control')
        check(all(np.array_equal(b[n],legacy[n]) and np.array_equal(b[n],candidate[n]) for n in b if n not in ('tke','tke_diss','tke_surf_corr','P_diss_v')),'only declared TKE accounting changes')
        check(np.array_equal(legacy['P_diss_v'],b['P_diss_v']) and np.array_equal(candidate['P_diss_v'][...,:-1],b['P_diss_v'][...,:-1]) and np.all(candidate['P_diss_v'][...,-1]==0),'surface-only TKE source candidate')
        totals={n:LD(0) for n in ('PE_change_J','internal_work_J','boundary_PE_input_J','surface_diagnostic_J','temperature_inventory_error','legacy_remaining_TKE_J','legacy_clipping_J','candidate_remaining_TKE_J','candidate_clipping_J','legacy_explicit_boundary_budget_defect_J','candidate_explicit_boundary_budget_defect_J')}
        max_tracer_error=0.;max_tke_error=0.;legacy_min=0.;candidate_min=0.
        for i in range(2,4):
            for j in range(2,4):
                h,d,z=(a[n].astype(LD) for n in ('dzt','dzw','zt'));width=d.copy();width[-1]/=2
                area=LD(a['area_t'][i,j]);kh=b['kappaH'][i,j].astype(LD);km=b['kappaM'][i,j].astype(LD)
                check(np.all(kh==LD(trial['tracer_diffusivity'])) and np.all(km==LD(s['momentum_diffusivity'])),'fixed prescribed coefficients')
                f=LD(trial['surface_temperature_flux']);check(LD(a['forc_temp_surface'][i,j])==f and np.all(a['forc_salt_surface']==0),'declared boundary flux')
                tm=matrix(h,kh[:-1]/d[:-1],dt)
                old_t=a['temp'][i,j,:,t0].astype(LD);new_t=b['temp'][i,j,:,t1].astype(LD)
                old_s=a['salt'][i,j,:,t0].astype(LD);new_s=b['salt'][i,j,:,t1].astype(LD)
                rhs=old_t.copy();rhs[-1]+=dt*f/h[-1]
                dense_t=np.linalg.solve(tm,np.asarray(rhs,dtype=float));dense_s=np.linalg.solve(tm,np.asarray(old_s,dtype=float))
                check(np.allclose(dense_t,new_t,rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']) and np.allclose(dense_s,new_s,rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'independent dense BE tracer equations')
                max_tracer_error=max(max_tracer_error,float(np.max(abs(dense_t-new_t))),float(np.max(abs(dense_s-new_s))))
                temp_error=np.sum((new_t-old_t)*h)-dt*f;salt_error=np.sum((new_s-old_s)*h)
                check(abs(temp_error)<=LD(crit['inventory_relative'])*max(1,np.sum(abs(old_t)*h),abs(dt*f)) and abs(salt_error)<=LD(crit['inventory_relative'])*np.sum(abs(old_s)*h),'surface temperature and salt inventories')
                density=rho*(-bt*(new_t-LD(constants['theta0']))+bs*(new_s-LD(constants['S0'])))
                check(np.allclose(b['rho'][i,j,:,t1],density,rtol=crit['native_equation_rtol'],atol=1e-13),'analytic EOS endpoint')
                nnew=-g/rho*(density[1:]-density[:-1])/d[:-1]
                check(np.all(nnew>0),'stable endpoint')
                internal=-g*rho*dt*area*np.sum(kh[:-1]*(-bt*(new_t[1:]-new_t[:-1])+bs*(new_s[1:]-new_s[:-1]))*(z[1:]-z[:-1])/d[:-1])
                boundary=-g*rho*bt*z[-1]*dt*f*area
                pe=g*rho*area*np.sum(z*h*(-bt*(new_t-old_t)+bs*(new_s-old_s)))
                work=(b['P_diss_v'][i,j]+b['P_diss_nonlin'][i,j]).astype(LD)
                work_internal=rho*dt*area*np.sum(work[:-1]*width[:-1]);work_surface=rho*dt*area*work[-1]*width[-1]
                pe_bound=LD(crit['PE_recovery_bound_J'])/4
                check(abs(internal-work_internal)<=pe_bound,'interior diagnostic is internal PE conversion')
                check(abs(boundary-work_surface)<=pe_bound,'surface diagnostic equals prescribed boundary PE input')
                check(abs(pe-internal-boundary)<=pe_bound,'exact finite PE change separates internal and boundary work')
                tk=matrix(width,LD(s['alpha_tke'])*.5*(km[:-1]+km[1:])/h[1:],dt)
                check(np.all(b['sqrttke'][i,j]==0) and np.all(b['mxl'][i,j]>0),'zero incoming TKE dissipation rate')
                for label,endpoint,source_work in [('legacy',legacy,work),('candidate',candidate,np.r_[work[:-1],LD(0)])]:
                    q=np.linalg.solve(tk,np.asarray(-dt*source_work,dtype=float));clip=max(LD(0),-LD(q[-1]))*width[-1]*area*rho
                    q[-1]=max(0,q[-1]);actual=endpoint['tke'][i,j,:,t1].astype(LD)
                    check(np.allclose(actual,q,rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'independent implicit '+label+' TKE')
                    check(abs(rho*dt*area*LD(endpoint['tke_surf_corr'][i,j])-clip)<=500*eps*max(1,clip),'surface clipping '+label)
                    check(np.all(endpoint['tke_diss'][i,j]==0),'zero incoming-rate TKE dissipation '+label)
                    bank=rho*area*np.sum(actual*width);source=rho*dt*area*np.sum(source_work*width)
                    bank_bound=LD(crit['energy_roundoff_eps_multiplier'])*eps*max(1,np.sum(abs(actual)*width)*rho*area,abs(source),clip)
                    check(abs(bank+source-clip)<=bank_bound,'source diffusion and clipping inventory '+label)
                    defect=pe+bank-clip-boundary
                    if label=='candidate':check(abs(defect)<=pe_bound+bank_bound,'candidate energy budget includes external boundary PE input')
                    else:check(abs(defect+boundary)<=pe_bound+bank_bound,'legacy charge repeats boundary work in TKE')
                    totals[label+'_remaining_TKE_J']+=bank;totals[label+'_clipping_J']+=clip;totals[label+'_explicit_boundary_budget_defect_J']+=defect
                    max_tke_error=max(max_tke_error,float(np.max(abs(actual-q))))
                legacy_min=min(legacy_min,float(legacy['tke'][i,j,:,t1].min()));candidate_min=min(candidate_min,float(candidate['tke'][i,j,:,t1].min()))
                totals['PE_change_J']+=pe;totals['internal_work_J']+=internal;totals['boundary_PE_input_J']+=boundary;totals['surface_diagnostic_J']+=work_surface;totals['temperature_inventory_error']+=temp_error*area
        if trial['tracer_diffusivity']==0:
            check(np.all(candidate['tke']==0) and np.all(candidate['tke_surf_corr']==0),'pure boundary forcing creates no candidate TKE or clipping')
            check(totals['internal_work_J']==0,'no internal mixing work at zero diffusivity')
        else:check(candidate_min<crit['negative_threshold'],'background deficit retained rather than hidden')
        result['cases'].append(dict(**trial,**{n:float(v) for n,v in totals.items()},maximum_tracer_error=max_tracer_error,maximum_TKE_error=max_tke_error,legacy_minimum_TKE=legacy_min,candidate_minimum_TKE=candidate_min))
    result.update(status='verified',surface_term_is_boundary_PE_input=True,interior_only_candidate_pure_forcing_absorbing=True,background_deficits_retained=True)


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,
        scope='Six isolated native linear-EOS column compositions with independent dense and finite PE recovery. Candidate reclassifies prescribed boundary input; it does not fund background work or establish full trajectories, products, nonlinear/global support.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result.get(k) for k in ('status','checks','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
