"""Independent native concurrent physical/background-bank work reconstruction."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
from scipy.optimize import brentq
from native_wbank_spectral_audit_v1 import spectral_reference

B=Path(__file__).resolve().parent
SP=B/'native-background-implicit-primal-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-implicit-primal-saved-v1.json'
assert not OUT.exists()
START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,cases=[],native_pairs_checked=0,new_native_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def check(condition,name):
    result['checks']+=1;assert bool(condition),name


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def functions(item,names,scope):
    p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


def run():
    checked(SPEC['producer'])
    raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer'])
    check(raw['producer']==primary['producer'] and raw['status']=='measured' and raw['stage']=='complete' and raw['native_steps']==4 and raw['AD_calls']==0,'complete bounded concurrent pilot')
    prerequisite=json.loads(checked(primary['prerequisite']).read_text());check(prerequisite['status']=='verified' and prerequisite['finite_background_bank_admitted'],'verified separate funding mechanisms')
    guard=json.loads(checked(SPEC['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean native guard')
    for n in ('policy','simulation_helper','primitive','carry_helper','V4_policy'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    with zipfile.ZipFile(raw['provenance']['source_snapshot']) as z:check({n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}==raw['provenance']['source_sha256'],'complete native source archive')
    calibration=json.loads(checked(primary['spectral_oracle_verification']).read_text());check(calibration['status']=='verified','calibrated spectral reference');checked(calibration['oracle'])
    cal=json.loads(checked(calibration['specification']).read_text());solver=dict(np=np,LD=LD)
    functions(cal['solver_helper'],{'matrix','solve','shear_source'},solver);functions(cal['column_helper'],{'bank_flux'},solver)
    constants={}
    for node in ast.parse(checked(cal['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),cal['eos']['path'],'eval'),{},constants)
    v4=json.loads(checked(primary['V4_reference']).read_text());vc=next(c for c in v4['cases'] if c['label']=='empty-coupled');reference=read(vc['initial'])
    settings=raw['settings'];crit=primary['criteria'];dt=LD(primary['dt_seconds']);rho=LD(settings['rho_0']);g=LD(settings['grav']);bt=LD(constants['betaT']);bs=LD(constants['betaS']);eps=LD(np.finfo(float).eps)
    for n,v in settings.items():
        if n!='identifier':check(v==vc['settings'][n],'unchanged physical setting '+n)
    v5=json.loads(checked(primary['V5_concurrent_reference']).read_text());checked(primary['V5_policy'])
    products=json.loads(checked(primary['suboperator_product_verification']).read_text());check(products['status']=='verified' and products['limiter_products_admitted'],'verified implicit suboperator products')
    result['V5_bitwise_primal_cases']=[]
    extras={'research_background_energy','research_background_kappa','research_background_work','research_background_factor','research_boundary_pe_flux'}
    for trial,case in zip(primary['trials'],raw['cases'],strict=True):
        check(all(case[n]==v for n,v in trial.items()),'declared trial')
        a,b=read(case['initial']),read(case['endpoint']);check(a.keys()==b.keys() and len(a)==150 and set(a)-set(reference)==extras,'complete150field carry')
        old_case=next(c for c in v5['cases'] if c['label']==case['label']);old_a,old_b=read(old_case['initial']),read(old_case['endpoint'])
        check(a.keys()==old_a.keys() and all(np.array_equal(a[n],old_a[n]) for n in a),'all150initial fields identical to V5')
        check(b.keys()==old_b.keys() and all(np.allclose(b[n],old_b[n],rtol=crit['V4_parity_rtol'],atol=crit['V4_parity_atol']) for n in b),'all150endpoint fields preserve V5primal parity')
        result['V5_bitwise_primal_cases'].append(dict(label=case['label'],bitwise=all(np.array_equal(b[n],old_b[n]) for n in b)))

        check(all(a[n].shape==b[n].shape and a[n].dtype==b[n].dtype and np.isfinite(b[n]).all() for n in a),'finite complete fields')
        check(all(np.array_equal(a[n],reference[n]) for n in reference if n!='forc_temp_surface'),'exact mixed-empty sheared input')
        t0,t1=int(a['tau']),int(b['tau']);check(t1==int(a['taup1']) and int(b['taum1'])==t0 and int(b['taup1'])==int(a['taum1']),'history rotation')
        check(float(b['time']-a['time'])==dt and int(b['itt'])==int(a['itt'])+1 and int(b['carry_failure_code'])==0 and int(b['carry_failed_iteration'])==-1,'native clocks and status')
        check(all(np.array_equal(a[n],b[n]) for n in ('dzt','dzw','zt','zw','area_t','area_u','area_v','maskT','maskU','maskV','maskW','kbot','ht')),'fixed geometry')
        check(all(np.array_equal(a[n],b[n]) for n in a if n.startswith('diagnostic_')),'disabled diagnostic carry')
        check(all(np.array_equal(a[n][...,t0],b[n][...,t0]) for n in ('temp','salt','u','v','tke','Nsqr')),'incoming history preserved')
        check(np.all(b['research_background_energy']>=0) and np.all(b['tke'][2:4,2:4,:,t1]>=0),'strict nonnegative reservoirs')
        check(np.all(b['tke_surf_corr']==0) and np.all(b['P_diss_nonlin']==0),'no clipping or nonlinear work')
        midpoint=dict(b)
        for n in ('u','v'):
            midpoint[n]=b[n].astype(LD).copy();midpoint[n][...,t1]=.5*(a[n][...,t0].astype(LD)+b[n][...,t1].astype(LD))
        source=solver['shear_source'](midpoint)
        check(np.allclose(source[2:4,2:4],b['K_diss_v'][2:4,2:4],rtol=1e-12,atol=1e-18),'independent staggered midpoint source')
        check(all(np.max(abs(b[n][2:4,2:4,:,t0]))*dt<=1e-11 for n in ('du','dv','dtemp','dsalt')) and np.max(abs(b['w'][2:4,2:4,:,t1]))<=1e-11,'no extra stage work or tracer tendency')
        names=('initial_TKE_J','remaining_TKE_J','physical_work_J','background_work_J','initial_background_J','remaining_background_J','PE_change_J','boundary_PE_input_J','physical_shear_J','KE_change_J','heat_J','recovery_bound_J','net_transport_J')
        totals={n:LD(0) for n in names};max_root=0.;max_physical_bank=0.;max_background_bank=0.;max_factor_error=0.;max_cap=0.;active=[];imported_empty=LD(0)
        for i in range(2,4):
            for j in range(2,4):
                h,d,z,zw=(a[n].astype(LD) for n in ('dzt','dzw','zt','zw'));width=d.copy();width[-1]/=2;area=LD(a['area_t'][i,j]);volume=area*h;wv=area*width
                old=np.stack([a[n][i,j,:,t0] for n in ('temp','salt','u','v','tke','Nsqr')]).astype(LD)
                new=np.stack([b[n][i,j,:,t1] for n in ('temp','salt','u','v','tke','Nsqr')]).astype(LD)
                density=rho*(-bt*(new[0]-LD(constants['theta0']))+bs*(new[1]-LD(constants['S0'])))
                nnew=g*(bt*np.diff(new[0])-bs*np.diff(new[1]))/d[:-1];check(np.all(nnew>0) and np.allclose(new[5],np.r_[nnew,nnew[-1]],rtol=1e-11,atol=1e-14),'stable actual EOS')
                check(np.allclose(b['rho'][i,j,:,t1],density,rtol=1e-12,atol=1e-13),'independent endpoint density')
                nmid=.5*(old[5]+new[5]);gamma=LD(settings['c_eps'])*np.sqrt(nmid/2);a_rate=LD(settings['c_k'])*np.sqrt(2/nmid)
                k=b['kappaM'][i,j].astype(LD);extra=b['research_background_kappa'][i,j].astype(LD);total=b['kappaH'][i,j].astype(LD);mean=b['tke_diss'][i,j].astype(LD)/gamma
                check(np.all(k>=0) and np.all(mean>=0) and np.allclose(total,k+extra,rtol=1e-12,atol=0),'nonnegative separate actual coefficients')
                root=float(np.max(abs(k-a_rate*mean)/np.maximum(k,a_rate*mean)));max_root=max(max_root,root);check(root<=crit['root_absolute'],'physical all-four moment root')
                limit=np.minimum(-zw+d/2,LD(a['ht'][i,j])+zw);cap=float(max(np.max(np.sqrt(2*old[4]/old[5])/limit),np.max(np.sqrt(2*mean/nmid)/limit)));max_cap=max(max_cap,cap)
                check(cap<crit['maximum_internal_cap_fraction'] and np.max(k)<settings['kappaM_max'],'inactive constitutive caps')
                expected_length=np.maximum(LD(settings['mxl_min']),np.minimum(np.sqrt(2*old[4])/np.sqrt(np.maximum(LD('1e-12'),old[5])),limit))
                check(np.allclose(b['mxl'][i,j],expected_length,rtol=1e-12,atol=0) and np.allclose(b['sqrttke'][i,j],np.sqrt(old[4]),rtol=1e-12,atol=0) and np.all(b['Prandtlnumber'][i,j]==1),'incoming native constitutive diagnostics')
                f=LD(trial['surface_temperature_flux']);check(LD(a['forc_temp_surface'][i,j])==f and np.all(a['forc_salt_surface']==0),'declared surface forcing')
                coefficients=[total,total,.5*(b['kappaM'][i,j]+b['kappaM'][i+1,j]),.5*(b['kappaM'][i,j]+b['kappaM'][i,j+1])]
                for index,coefficient in enumerate(coefficients):
                    m=solver['matrix'](coefficient,h,d,dt/2);rhs=2*old[index]-m@old[index]
                    if index==0:rhs[-1]+=dt*f/h[-1]
                    check(np.allclose(new[index],solver['solve'](m,rhs),rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'independent actual tracer/friction CN')
                    diagnostic=b[('dtemp_vmix','dsalt_vmix','du_mix','dv_mix')[index]][i,j]
                    check(np.allclose(dt*diagnostic,new[index]-old[index],rtol=1e-11,atol=1e-11),'native stage tendency')
                q=np.stack([solver['bank_flux'](x,k,settings['alpha_tke'],h,width) for x in np.eye(4,dtype=LD)],axis=1)
                check(np.min(q-np.diag(np.diag(q)))>=0 and np.max(abs(width@q))<=500*eps*np.sum(abs(width[:,None]*q)),'conservative Metzler transport')
                production=source[i,j];loss=gamma+np.r_[a_rate[:-1]*nmid[:-1],LD(0)]
                moments=spectral_reference(old[4],production,loss,q,dt,width)
                check(moments.success and np.allclose(new[4],moments.y[:4,-1],rtol=1e-11,atol=1e-16) and np.allclose(mean,moments.y[4:,-1]/dt,rtol=1e-11,atol=1e-16),'independent forced-linear endpoint and mean')
                physical_work=np.r_[dt*k[:-1]*nmid[:-1],LD(0)];background_work=np.r_[dt*extra[:-1]*nmid[:-1],LD(0)];heat=dt*gamma*mean;transport=dt*q@mean
                balance=old[4]+dt*production+transport-new[4]-physical_work-heat;scale=np.max(old[4]+dt*production+np.maximum(transport,0));bank_error=float(np.max(abs(balance))/scale)
                max_physical_bank=max(max_physical_bank,bank_error);check(bank_error<=crit['bank_relative_eps']*eps,'per-interface physical source transport work heat identity')
                initial_bg=a['research_background_energy'][i,j].astype(LD);remaining_bg=b['research_background_energy'][i,j].astype(LD)
                check(np.all(initial_bg[:-1]==LD(trial['background_specific_energy'])) and initial_bg[-1]==0,'declared background bank')
                bg_scale=np.maximum(initial_bg,background_work);bg_error=abs(remaining_bg-initial_bg+background_work)
                check(np.all(bg_error<=crit['bank_relative_eps']*eps*bg_scale),'independent background debit')
                max_background_bank=max(max_background_bank,float(np.max(np.divide(bg_error,bg_scale,out=np.zeros_like(bg_error),where=bg_scale>0))))
                check(np.allclose(b['research_background_work'][i,j],background_work/dt,rtol=1e-12,atol=1e-18) and np.allclose(b['P_diss_v'][i,j],(physical_work+background_work)/dt,rtol=1e-12,atol=1e-18),'actual work split credited once')
                factor=LD(b['research_background_factor'][i,j]);check(np.allclose(extra,np.r_[LD('2e-5')*factor*np.ones(3,dtype=LD),LD(0)],rtol=1e-12,atol=0),'actual common background factor')
                def debit_at(x):
                    coefficients=k+np.r_[LD('2e-5')*LD(x)*np.ones(3,dtype=LD),LD(0)];m=solver['matrix'](coefficients,h,d,dt/2)
                    rhs=2*old[0]-m@old[0];rhs[-1]+=dt*f/h[-1]
                    t=solver['solve'](m,rhs);s=solver['solve'](m,2*old[1]-m@old[1]);n=g*(bt*np.diff(t)-bs*np.diff(s))/d[:-1]
                    return dt*LD('2e-5')*LD(x)*.5*(old[5,:-1]+n)
                expected=1. if np.max(debit_at(1.)-initial_bg[:-1])<=0 else brentq(lambda x:float(np.max(debit_at(x)-initial_bg[:-1])),0.,1.,xtol=1e-15,rtol=1e-14)
                factor_error=float(abs(factor-LD(expected)));max_factor_error=max(max_factor_error,factor_error);check(factor_error<=LD(2)**-48+crit['bank_relative_eps']*eps,'independently maximal feasible background flux')
                if trial['label'].startswith('limited'):
                    index=int(np.argmin(remaining_bg[:-1]));active.append(index);check(0<factor<1 and remaining_bg[index]<=crit['bank_relative_eps']*eps*initial_bg[index],'active limiting background interface')
                else:check(factor==1 and np.all(remaining_bg[:-1]>0),'ample background branch')
                pe=rho*g*np.sum((-bt*(new[0]-old[0])+bs*(new[1]-old[1]))*volume*z);boundary=-g*rho*bt*z[-1]*dt*f*area
                physical_j,background_j,source_j,heat_j,transport_j=[rho*np.sum(v*wv) for v in (physical_work,background_work,dt*production,heat,transport)]
                e0,e1=[rho*np.sum(x[4]*wv) for x in (old,new)];bg0=rho*np.sum(initial_bg*wv);bg1=rho*np.sum(remaining_bg*wv)
                dk=rho/2*np.sum((new[2:4]-old[2:4])*(new[2:4]+old[2:4])*volume);ke0,ke1=[rho/2*np.sum(x[2:4]**2*volume) for x in (old,new)]
                pe0=rho*g*np.sum((-bt*(old[0]-LD(constants['theta0']))+bs*(old[1]-LD(constants['S0'])))*volume*z)
                bound=500*eps*(abs(ke0)+abs(ke1)+abs(pe0)+abs(pe0+pe)+abs(e0)+abs(e1)+abs(source_j)+abs(physical_j)+abs(heat_j)+abs(bg0)+abs(bg1)+abs(background_j)+abs(boundary)+1)
                check(abs(pe-boundary-physical_j-background_j)<=LD(crit['PE_recovery_bound_J'])/4,'finite PE work split and boundary input')
                check(abs(dk+source_j)<=bound and abs(dk+pe+e1-e0+bg1-bg0+heat_j-boundary)<=bound,'complete KE PE physical/background bank heat boundary recovery')
                check(abs(LD(b['research_boundary_pe_flux'][i,j])*dt*area-boundary)<=LD(crit['PE_recovery_bound_J'])/4,'separate signed boundary energy diagnostic')
                for index in range(2):
                    residual=np.sum((new[index]-old[index])*volume)-(area*dt*f if index==0 else 0)
                    check(abs(residual)<=LD(crit['inventory_relative'])*max(1,abs(np.sum(old[index]*volume))),'forced tracer inventories')
                values=(e0,e1,physical_j,background_j,bg0,bg1,pe,boundary,source_j,dk,heat_j,bound,transport_j)
                for n,v in zip(names,values,strict=True):totals[n]+=v
                imported_empty+=rho*transport[1]*wv[1]
        residual=totals['KE_change_J']+totals['PE_change_J']+totals['remaining_TKE_J']-totals['initial_TKE_J']+totals['remaining_background_J']-totals['initial_background_J']+totals['heat_J']-totals['boundary_PE_input_J']
        pe_residual=totals['PE_change_J']-totals['boundary_PE_input_J']-totals['physical_work_J']-totals['background_work_J']
        check(abs(residual)<=totals['recovery_bound_J'] and abs(pe_residual)<=LD(crit['PE_recovery_bound_J']),'whole native energy and finite PE recovery')
        check(imported_empty>0 and totals['physical_work_J']>0 and totals['background_work_J']>0,'concurrent funded mixing and empty-interface import')
        result['cases'].append(dict(**trial,**{n:float(v) for n,v in totals.items()},energy_residual_J=float(residual),PE_work_residual_J=float(pe_residual),maximum_physical_bank_relative_error=max_physical_bank,maximum_background_bank_relative_error=max_background_bank,maximum_root_residual=max_root,maximum_factor_error=max_factor_error,maximum_internal_cap_fraction=max_cap,active_background_interfaces=active,imported_initially_empty_interface_J=float(imported_empty),selected_factor=case['selected_background_factor'][0][0]))
        result['native_pairs_checked']+=1
    check(result['native_pairs_checked']==4,'all four concurrent pairs')
    result.update(status='verified',concurrent_bank_primal_admitted=True,V5_primal_parity_passes=True)


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,
        scope='Four14.0625snative mixed-empty sheared concurrent-bank steps. Independent physical/background work split, midpoint source, transported physical moments, actual finite PE/boundary and complete energy. No longer-horizon, active-limiter AD or global adoption.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','checks','native_pairs_checked','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
