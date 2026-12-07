"""Independent finite-background-bank native pilot reconstruction."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
from scipy.optimize import brentq
from native_wbank_spectral_audit_v1 import build_auditor

B=Path(__file__).resolve().parent
SP=B/'native-background-bank-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-bank-saved-v1.json'
assert not OUT.exists()
START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,cases=[],native_pairs_checked=0,new_native_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def check(condition,name):
    result['checks']+=1;assert bool(condition),name


def functions(item,names,scope):
    p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


def run():
    checked(SPEC['producer'])
    raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text())
    checked(raw['producer']);check(raw['producer']==primary['producer'],'frozen producer')
    check(raw['status']=='measured' and raw['stage']=='complete' and raw['native_steps']==7 and raw['AD_calls']==0,'complete bounded pilot')
    guard=json.loads(checked(SPEC['parent_guard']).read_text())
    check('status' not in guard and 'stop_reason' not in guard and guard['resource_budget']['seconds']<=primary['budget']['timeout_seconds'],'clean native guard')
    for n in ('policy','simulation_helper','primitive','carry_helper','V4_policy'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    check(raw['policy']['helper']==primary['policy'] and raw['policy']['primitive']==primary['primitive'],'selected research policy')
    with zipfile.ZipFile(raw['provenance']['source_snapshot']) as z:
        check({n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}==raw['provenance']['source_sha256'],'complete native source archive')
    calibration=json.loads(checked(primary['spectral_oracle_verification']).read_text());check(calibration['status']=='verified','calibrated physical oracle')
    cal=json.loads(checked(calibration['specification']).read_text());checked(calibration['oracle'])
    audit,_=build_auditor(cal['physical_helper'],cal['column_helper'],cal['solver_helper'],cal['eos'],check,checked)
    solver=dict(np=np,LD=LD);functions(cal['solver_helper'],{'matrix','solve'},solver)
    constants={}
    for node in ast.parse(checked(cal['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),cal['eos']['path'],'eval'),{},constants)
    v4=json.loads(checked(primary['V4_reference']).read_text());v4_proof=json.loads(checked(primary['V4_verification']).read_text())
    check(v4_proof['status']=='verified','verified V4reference')
    v4case=next(c for c in v4['cases'] if c['label']=='empty-coupled');va,vb=read(v4case['initial']),read(v4case['endpoint'])
    settings=raw['settings'];crit=primary['criteria'];dt=LD(primary['dt_seconds']);rho=LD(settings['rho_0']);g=LD(settings['grav']);bt=LD(constants['betaT']);bs=LD(constants['betaS']);eps=LD(np.finfo(float).eps)
    extras={'research_background_energy','research_background_kappa','research_background_work','research_background_factor','research_boundary_pe_flux'}
    for trial,case in zip(primary['trials'],raw['cases'],strict=True):
        check(all(case[n]==v for n,v in trial.items()),'trial identity')
        a,b=read(case['initial']),read(case['endpoint'])
        check(a.keys()==b.keys() and set(a)-set(va)==extras and len(a)==150,'complete150field carry')
        check(all(a[n].shape==b[n].shape and a[n].dtype==b[n].dtype and np.isfinite(b[n]).all() for n in a),'finite complete native fields')
        t0,t1=int(a['tau']),int(b['tau'])
        check(float(b['time']-a['time'])==dt and int(b['itt'])==int(a['itt'])+1,'native clock')
        check(t1==int(a['taup1']) and int(b['taum1'])==t0 and int(b['taup1'])==int(a['taum1']),'history rotation')
        check(int(b['carry_failure_code'])==0 and int(b['carry_failed_iteration'])==-1,'native status')
        check(all(np.array_equal(a[n],b[n]) for n in a if n.startswith('diagnostic_')),'disabled diagnostics')
        check(all(np.array_equal(a[n],b[n]) for n in ('dzt','dzw','zt','zw','area_t','area_u','area_v','maskT','maskU','maskV','maskW','kbot','ht')),'fixed geometry')
        check(all(np.array_equal(a[n][...,t0],b[n][...,t0]) for n in ('temp','salt','u','v','tke','Nsqr')),'incoming physical history preserved')
        check(np.all(b['research_background_energy']>=0) and np.all(b['tke'][2:4,2:4,:,t1]>=0),'strict nonnegative reservoirs')
        check(np.all(b['tke_surf_corr']==0) and np.all(b['P_diss_nonlin']==0),'no clipping or nonlinear work')
        if trial['label']=='V4-control':
            check(all(np.array_equal(a[n],va[n]) for n in va),'exact original V4input')
            check(all(np.allclose(b[n],vb[n],rtol=crit['V4_parity_rtol'],atol=crit['V4_parity_atol']) for n in vb),'all shared V4fields retain parity')
            check(all(np.all(b[n][2:4,2:4]==0) for n in extras),'disabled background control')
            physical=audit({n:a[n] for n in va},{n:b[n] for n in vb},settings,crit['PE_recovery_bound_J'])
            result['cases'].append(dict(**trial,V4_shared_fields=145,V4_parity_passes=True,physical=physical))
            result['native_pairs_checked']+=1;continue
        check(all(np.all(a[n]==0) and np.all(b[n]==0) for n in ('tke','u','v','w','kappaM','K_diss_v','tke_diss')),'zero physical-TKE and shear mechanism')
        check(all(np.all(b[n]==0) for n in ('du','dv','dtemp','dsalt','P_diss_adv','K_diss_bot')),'no hidden flow or tracer source')
        totals={n:LD(0) for n in ('initial_background_J','remaining_background_J','background_work_J','PE_change_J','boundary_PE_input_J','temperature_inventory_residual')}
        factor_errors=[];active=[];max_bank_error=0.;maximum_tracer_error=0.
        for i in range(2,4):
            for j in range(2,4):
                h,d,z=(a[n].astype(LD) for n in ('dzt','dzw','zt'));width=d.copy();width[-1]/=2;area=LD(a['area_t'][i,j])
                old_t=a['temp'][i,j,:,t0].astype(LD);old_s=a['salt'][i,j,:,t0].astype(LD)
                new_t=b['temp'][i,j,:,t1].astype(LD);new_s=b['salt'][i,j,:,t1].astype(LD)
                old_density=rho*(-bt*(old_t-LD(constants['theta0']))+bs*(old_s-LD(constants['S0'])))
                old_n=-g/rho*np.diff(old_density)/d[:-1]
                f=LD(trial['surface_temperature_flux']);available=a['research_background_energy'][i,j].astype(LD)
                check(np.all(available[:-1]==LD(trial['background_specific_energy'])) and available[-1]==0,'declared finite bank')
                check(LD(a['forc_temp_surface'][i,j])==f and np.all(a['forc_salt_surface']==0),'declared boundary forcing')

                def independent(factor):
                    k=np.r_[LD('2e-5')*LD(factor)*np.ones(3,dtype=LD),LD(0)]
                    m=solver['matrix'](k,h,d,dt/2)
                    rhs_t=(2*np.eye(4,dtype=LD)-m)@old_t;rhs_t[-1]+=dt*f/h[-1]
                    rhs_s=(2*np.eye(4,dtype=LD)-m)@old_s
                    t=solver['solve'](m,rhs_t);s=solver['solve'](m,rhs_s)
                    density=rho*(-bt*(t-LD(constants['theta0']))+bs*(s-LD(constants['S0'])))
                    n=-g/rho*np.diff(density)/d[:-1]
                    work=np.r_[dt*k[:-1]*.5*(old_n+n),LD(0)]
                    return t,s,n,work

                factor=LD(b['research_background_factor'][i,j]);dense_t,dense_s,dense_n,oracle_debit=independent(factor)
                check(np.allclose(new_t,dense_t,rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']) and np.allclose(new_s,dense_s,rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'independent dense centered tracers')
                maximum_tracer_error=max(maximum_tracer_error,float(np.max(abs(dense_t-new_t))),float(np.max(abs(dense_s-new_s))))
                density=rho*(-bt*(new_t-LD(constants['theta0']))+bs*(new_s-LD(constants['S0'])))
                new_n=-g/rho*np.diff(density)/d[:-1];nmid=.5*(old_n+new_n)
                check(np.all(new_n>0) and np.allclose(b['rho'][i,j,:,t1],density,rtol=1e-12,atol=1e-13),'stable independent EOS')
                check(np.allclose(b['Nsqr'][i,j,:,t1],np.r_[new_n,new_n[-1]],rtol=1e-12,atol=1e-15),'native stratification')
                k=np.r_[LD('2e-5')*factor*np.ones(3,dtype=LD),LD(0)]
                check(np.allclose(b['research_background_kappa'][i,j],k,rtol=1e-12,atol=0) and np.array_equal(b['kappaH'][i,j],b['research_background_kappa'][i,j]),'selected actual background flux')
                debit=np.r_[dt*k[:-1]*nmid,LD(0)];remaining=b['research_background_energy'][i,j].astype(LD)
                scale=np.maximum(abs(available),abs(debit));error=abs(remaining-available+debit)
                check(np.all(error<=LD(crit['bank_relative_eps'])*eps*scale),'independent per-interface bank debit')
                max_bank_error=max(max_bank_error,float(np.max(np.divide(error,scale,out=np.zeros_like(error),where=scale>0))))
                check(np.allclose(b['research_background_work'][i,j],debit/dt,rtol=1e-12,atol=1e-18) and np.array_equal(b['P_diss_v'][i,j],b['research_background_work'][i,j]),'work diagnostic funds actual flux once')
                if trial['background_specific_energy']==0:expected=0.
                elif np.max(independent(1.)[3][:-1]-available[:-1])<=0:expected=1.
                else:expected=brentq(lambda x:float(np.max(independent(x)[3][:-1]-available[:-1])),0.,1.,xtol=1e-15,rtol=1e-14)
                factor_error=abs(factor-LD(expected));factor_errors.append(float(factor_error))
                check(factor_error<=LD(2)**-48+LD(crit['bank_relative_eps'])*eps,'independently maximal feasible flux')
                if trial['label'].startswith('limited'):
                    active_index=int(np.argmin(remaining[:-1]));active.append(active_index)
                    check(0<factor<1 and remaining[active_index]<=LD(crit['bank_relative_eps'])*eps*available[active_index],'limiting bank exhausted within original roundoff')
                if trial['label'].startswith('zero'):check(factor==0 and np.all(remaining==0),'empty bank cannot fund interior flux')
                if trial['label'].startswith('ample'):check(factor==1 and np.all(remaining[:-1]>0),'ample bank admits full flux')
                temperature_error=np.sum((new_t-old_t)*h)-dt*f;salt_error=np.sum((new_s-old_s)*h)
                check(abs(temperature_error)<=LD(crit['inventory_relative'])*np.sum(abs(old_t)*h) and abs(salt_error)<=LD(crit['inventory_relative'])*np.sum(abs(old_s)*h),'tracer inventories including boundary input')
                check(np.allclose(dt*b['dtemp_vmix'][i,j],new_t-old_t,rtol=1e-11,atol=1e-11) and np.allclose(dt*b['dsalt_vmix'][i,j],new_s-old_s,rtol=1e-11,atol=1e-11),'native mixing tendencies')
                pe=rho*g*area*np.sum(z*h*(-bt*(new_t-old_t)+bs*(new_s-old_s)))
                boundary=-g*rho*bt*z[-1]*dt*f*area
                work=rho*area*np.sum(debit*width)
                check(abs(pe-boundary-work)<=LD(crit['PE_recovery_bound_J'])/4,'finite PE equals background work plus boundary input')
                check(abs(LD(b['research_boundary_pe_flux'][i,j])*dt*area-boundary)<=LD(crit['PE_recovery_bound_J'])/4,'separate signed boundary PE flux')
                totals['initial_background_J']+=rho*area*np.sum(available*width);totals['remaining_background_J']+=rho*area*np.sum(remaining*width)
                totals['background_work_J']+=work;totals['PE_change_J']+=pe;totals['boundary_PE_input_J']+=boundary;totals['temperature_inventory_residual']+=temperature_error*area
        residual=totals['PE_change_J']+totals['remaining_background_J']-totals['initial_background_J']-totals['boundary_PE_input_J']
        check(abs(residual)<=LD(crit['PE_recovery_bound_J']),'whole native two-reservoir and boundary energy recovery')
        result['cases'].append(dict(**trial,**{n:float(v) for n,v in totals.items()},energy_residual_J=float(residual),maximum_bank_relative_error=max_bank_error,maximum_dense_tracer_error=maximum_tracer_error,maximum_factor_error=max(factor_errors),active_interfaces=active,selected_factor=case['selected_background_factor'][0][0]))
        result['native_pairs_checked']+=1
    check(result['native_pairs_checked']==7,'all native pairs reconstructed')
    result.update(status='verified',finite_background_bank_admitted=True,physical_TKE_remains_absorbing_in_six_cases=True,V4_control_preserved=True)


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,
        scope='Seven native full-step primal cases at14.0625s. Independent actual centered flux, separate reservoirs, surface PE input and established V4physical control. No active-limiter AD, longer-horizon, nonlinear/global or background source interpretation.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','checks','native_pairs_checked','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
