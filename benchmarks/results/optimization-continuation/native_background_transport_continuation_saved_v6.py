"""Saved-state decomposition of tracer, stress and pressure stage consistency."""
from pathlib import Path
import ast
import copy
import hashlib
import json
import time
import traceback
import numpy as np
from scipy.optimize import brentq
from native_wbank_spectral_audit_v1 import spectral_reference
B=Path(__file__).resolve().parent
SP=B/'native-background-transport-continuation-saved-v6-specification.json';SPEC=json.loads(SP.read_text())
OUT=B/'native-background-transport-continuation-saved-v6.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,new_native_steps=0,AD_calls=0,columns=[])


def ref(p):
    p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])

def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}

def check(okay,name):
    result['checks']+=1;assert bool(okay),name


def run():
    checked(SPEC['producer']);checked(SPEC['advection_source']);checked(SPEC['momentum_source']);raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer'])
    check(raw['status']=='measured' and raw['native_evaluations']==1,'one measured continuation')
    check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean native guard')
    for name in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[name])
    for item in primary['native_sources']+primary['stage_sources']:checked(item)
    checked(SPEC['kernel_order'])
    prior=json.loads(checked(primary['prior']).read_text());a,b=read(raw['initial']),read(raw['endpoint'])
    previous=read(prior['endpoint']);check(a.keys()==previous.keys() and all(np.array_equal(a[n],previous[n]) for n in a),'exact complete independently verified endpoint resumed')
    check(len(a)==150 and a.keys()==b.keys() and all(np.isfinite(v).all() and v.shape==a[n].shape for n,v in b.items()),'complete finite stage states')
    # Original independent dense CN/source/transport calibration.
    proof=json.loads(checked(SPEC['calibration']).read_text());source=checked(proof['producer']);oldspec=json.loads(checked(proof['specification']).read_text())
    functions=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)];setup=copy.deepcopy(next(n for n in functions if n.name=='run'))
    cut=next(i for i,n in enumerate(setup.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='base' for t in n.targets))
    setup.name='prepare';setup.body=setup.body[:cut]+ast.parse('return solver,constants').body
    scope=dict(np=np,LD=LD,Path=Path,ast=ast,json=json,hashlib=hashlib,brentq=brentq,spectral_reference=spectral_reference,SPEC=oldspec,result=dict(checks=0))
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions+[setup],type_ignores=[])),str(source),'exec'),scope);solver,constants=scope['prepare']()
    s=raw['settings'];dt=LD(s['dt_mom']);rho=LD(s['rho_0']);g=LD(s['grav']);bt=LD(constants['betaT']);bs=LD(constants['betaS']);eps=LD(np.finfo(float).eps);crit=primary['physical_criteria']
    r=(slice(2,4),slice(2,4));t0,t1,tm=int(a['tau']),int(b['tau']),int(a['taum1']);h=a['dzt'].astype(LD);d=a['dzw'].astype(LD);width=d.copy();width[-1]/=2
    friction={n:a[n].astype(LD)[:,:,:,t0]+dt*b['d'+n+'_mix'].astype(LD) for n in ('u','v')}
    native_stage={n:v.copy() for n,v in friction.items()}
    for n in ('u','v'):native_stage[n][r]=b[n][r][:,:,:,t1]
    periodic={n:b[n].astype(LD)[:,:,:,t1] for n in ('u','v')}
    def source_at(velocity):
        midpoint=dict(b)
        for n in ('u','v'):
            midpoint[n]=b[n].astype(LD).copy();midpoint[n][:,:,:,t1]=(a[n].astype(LD)[:,:,:,t0]+velocity[n])/2
        return solver['shear_source'](midpoint)
    spre=source_at(friction);recomputed_native_stage=source_at(native_stage);snative=b['K_diss_v'].astype(LD);speriodic=source_at(periodic)
    check(np.allclose(spre[r],b['K_diss_v'][r],rtol=1e-12,atol=1e-18),'stored friction diagnostic is pre-pressure source')
    predicted={};pre_mixing={};predict_errors={}
    for n in ('temp','salt'):
        predicted[n]=a[n].astype(LD)[:,:,:,t0]+dt*((LD('1.5')+LD(s['AB_eps']))*b['d'+n].astype(LD)[:,:,:,t0]-(LD('.5')+LD(s['AB_eps']))*a['d'+n].astype(LD)[:,:,:,tm])*a['maskT']
        pre_mixing[n]=b[n].astype(LD)[:,:,:,t1]-dt*b['d'+n+'_vmix'].astype(LD)
        predict_errors[n]=float(np.max(abs(predicted[n][r]-pre_mixing[n][r])))
        check(np.allclose(predicted[n][r],pre_mixing[n][r],rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'independent ABtracer predictor/history')
    # Hydrostatic quadrature and explicit/barotropic momentum update.
    ph=np.zeros_like(a['p_hydro'],dtype=LD);ph[...,-1]=LD('.5')*a['rho'][...,-1,t0].astype(LD)*g/rho*d[-1]*a['maskT'][...,-1]
    for k in range(2,-1,-1):ph[...,k]=a['maskT'][...,k]*(ph[...,k+1]+LD('.5')*d[k]*g/rho*(a['rho'][...,k+1,t0].astype(LD)+a['rho'][...,k,t0].astype(LD)))
    check(np.allclose(ph[r],b['p_hydro'][r],rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'independent hydrostatic quadrature')
    momentum_errors={};extra_ke=LD(0);friction_ke=LD(0)
    for n,axis in [('u',0),('v',1)]:
        psi=b['psi'][:,:,t1].astype(LD)
        grad=(psi[3:5,2:4]-psi[2:4,2:4])/(a['dxu'][2:4,None]*a['cost'][None,2:4]) if axis==0 else (psi[2:4,3:5]-psi[2:4,2:4])/a['dyu'][None,2:4]
        mask=a['maskU' if axis==0 else 'maskV'][r]
        update=friction[n][r]+dt*((LD('1.5')+LD(s['AB_eps']))*b['d'+n][r][:,:,:,t0].astype(LD)-(LD('.5')+LD(s['AB_eps']))*a['d'+n][r][:,:,:,tm].astype(LD))-dt*grad[...,None]*mask
        actual=b[n][r][:,:,:,t1].astype(LD);momentum_errors[n]=float(np.max(abs(update-actual)))
        check(np.allclose(update,actual,rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'independent explicit/pressure momentum update')
        area=a['area_'+n][r][...,None].astype(LD);volume=area*h*mask;old=a[n][r][:,:,:,t0].astype(LD)
        extra_ke+=rho/2*np.sum((actual-friction[n][r])*(actual+friction[n][r])*volume)
        friction_ke+=rho/2*np.sum((friction[n][r]-old)*(friction[n][r]+old)*volume)
    totals=dict(source_pre=LD(0),source_native=LD(0),source_periodic=LD(0),mix_PE=LD(0),adv_PE=LD(0),boundary=LD(0),work_reported=LD(0),work_true=LD(0),heat=LD(0),delta_E=LD(0),delta_B=LD(0),bank_defect=LD(0))
    flags=dict(original_root=True,original_physical_bank=True,original_spectral_friction_source=True,actual_source_spectral_replay=True,background_bank=True,tracer_mixing_PE=True,inactive_caps=True)
    for i in range(2,4):
        for j in range(2,4):
            k=b['kappaM'][i,j].astype(LD);kh=b['kappaH'][i,j].astype(LD);bg=b['research_background_kappa'][i,j].astype(LD);area=LD(a['area_t'][i,j]);wv=area*width
            old={n:a[n][i,j,:,t0].astype(LD) for n in ('temp','salt','u','v','tke','Nsqr')};end={n:b[n][i,j,:,t1].astype(LD) for n in old}
            trial={}
            for n in ('temp','salt'):
                m=solver['matrix'](kh,h,d,dt/2);reference=old[n][0] if n=='salt' else LD(0);y=old[n]-reference;rhs=2*y-m@y
                if n=='temp':rhs[-1]+=dt*LD(a['forc_temp_surface'][i,j])/h[-1]
                trial[n]=solver['solve'](m,rhs)+reference
                start=predicted[n][i,j]-reference;rhs=2*start-m@start
                if n=='temp':rhs[-1]+=dt*LD(a['forc_temp_surface'][i,j])/h[-1]
                check(np.allclose(solver['solve'](m,rhs)+reference,end[n],rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'actual CNafter predicted tracer')
            for n,axis in [('u',0),('v',1)]:
                coeff=(k+(b['kappaM'][i+1,j] if axis==0 else b['kappaM'][i,j+1]))/2;m=solver['matrix'](coeff,h,d,dt/2)
                check(np.allclose(solver['solve'](m,2*old[n]-m@old[n]),friction[n][i,j],rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'independent friction-stage CN')
            def ns(t,salt):
                values=g*(bt*np.diff(t)-bs*np.diff(salt))/d[:-1];return np.r_[values,values[-1]]
            nt=ns(trial['temp'],trial['salt']);npred=ns(predicted['temp'][i,j],predicted['salt'][i,j]);na=end['Nsqr'];ntrial=(old['Nsqr']+nt)/2;ntime=(old['Nsqr']+na)/2;nmix=(npred+na)/2;nactual=nmix
            check(np.allclose(b['P_diss_v'][i,j],np.r_[kh[:-1]*nmix[:-1],LD(0)],rtol=500*eps,atol=0),'centered mixing-stage physical plus background work')
            check(np.allclose(b['research_background_work'][i,j],np.r_[bg[:-1]*nmix[:-1],LD(0)],rtol=500*eps,atol=0),'centered mixing-stage background work')
            q=np.stack([solver['bank_flux'](x,k,s['alpha_tke'],h,width) for x in np.eye(4,dtype=LD)],axis=1)
            def moments(nmid,production):
                rate=LD(s['c_k'])*np.sqrt(2/nmid);gamma=LD(s['c_eps'])*np.sqrt(nmid/2);loss=gamma+np.r_[rate[:-1]*nmid[:-1],LD(0)]
                reference=spectral_reference(old['tke'],production,loss,q,dt,width);check(reference.success,'independent conditional spectral moments')
                return reference.y[:4,-1],reference.y[4:,-1]/dt,rate,gamma
            ep,mp,ap,gp=moments(ntrial,spre[i,j]);ec,mc,ac,gc=moments(nactual,spre[i,j]);en,mn,an,gn=moments(nactual,snative[i,j]);ef,mf,af,gf=moments(nactual,speriodic[i,j]);native_mean=b['tke_diss'][i,j].astype(LD)/gn
            root=float(np.max(abs(k-an*native_mean)/np.maximum(k,an*native_mean)));flags['original_root'] &= root<=crit['root_absolute']
            flags['original_spectral_friction_source'] &= bool(np.allclose(end['tke'],ec,rtol=1e-11,atol=1e-16) and np.allclose(native_mean,mc,rtol=1e-11,atol=1e-16))
            flags['actual_source_spectral_replay'] &= bool(np.allclose(end['tke'],en,rtol=1e-11,atol=1e-16) and np.allclose(native_mean,mn,rtol=1e-11,atol=1e-16))
            work=np.r_[dt*k[:-1]*nactual[:-1],LD(0)];bgwork=np.r_[dt*bg[:-1]*nactual[:-1],LD(0)];heat=dt*b['tke_diss'][i,j].astype(LD);transport=dt*q@native_mean
            bank_pre=old['tke']+dt*spre[i,j]+transport-end['tke']-work-heat;bank_native=old['tke']+dt*snative[i,j]+transport-end['tke']-work-heat
            scale=np.max(old['tke']+dt*spre[i,j]+np.maximum(transport,0));bank_error=float(np.max(abs(bank_pre))/scale);flags['original_physical_bank'] &= bank_error<=crit['bank_relative_eps']*eps
            b0=a['research_background_energy'][i,j].astype(LD);b1=b['research_background_energy'][i,j].astype(LD);flags['background_bank'] &= bool(np.all(abs(b1-b0+bgwork)<=crit['bank_relative_eps']*eps*np.maximum(b0,bgwork)))
            limit=np.minimum(-a['zw'].astype(LD)+d/2,LD(a['ht'][i,j])+a['zw'].astype(LD));cap=float(max(np.max(np.sqrt(2*old['tke']/old['Nsqr'])/limit),np.max(np.sqrt(2*native_mean/nactual)/limit)));flags['inactive_caps'] &= cap<crit['maximum_internal_cap_fraction']
            volume=area*h;z=a['zt'].astype(LD);pre_t=predicted['temp'][i,j];pre_s=predicted['salt'][i,j]
            mixpe=rho*g*np.sum((-bt*(end['temp']-pre_t)+bs*(end['salt']-pre_s))*volume*z);advpe=rho*g*np.sum((-bt*(pre_t-old['temp'])+bs*(pre_s-old['salt']))*volume*z)
            boundary=-rho*g*bt*z[-1]*dt*LD(a['forc_temp_surface'][i,j])*area
            reported=rho*np.sum((work+bgwork)*wv);true_work=rho*dt*np.sum(kh[:-1]*nmix[:-1]*wv[:-1]);flags['tracer_mixing_PE'] &= abs(mixpe-boundary-reported)<=LD(crit['PE_recovery_bound_J'])/4
            totals['source_pre']+=rho*dt*np.sum(spre[i,j]*wv);totals['source_native']+=rho*dt*np.sum(snative[i,j]*wv);totals['source_periodic']+=rho*dt*np.sum(speriodic[i,j]*wv)
            totals['mix_PE']+=mixpe;totals['adv_PE']+=advpe;totals['boundary']+=boundary;totals['work_reported']+=reported;totals['work_true']+=true_work;totals['heat']+=rho*np.sum(heat*wv);totals['delta_E']+=rho*np.sum((end['tke']-old['tke'])*wv);totals['delta_B']+=rho*np.sum((b1-b0)*wv);totals['bank_defect']+=rho*np.sum(bank_pre*wv)
            result['columns'].append(dict(i=i,j=j,actual_root_residual=root,root_trial_residual=float(np.max(abs(k-ap*mp)/np.maximum(k,ap*mp))),original_physical_bank_relative_error=bank_error,
                friction_source_endpoint_error=float(np.max(abs(end['tke']-ec))),native_stage_endpoint_error=float(np.max(abs(end['tke']-en))),periodic_source_endpoint_error=float(np.max(abs(end['tke']-ef))),
                tracer_target_shift=float(np.max(abs(ap*mp-ac*mc))),native_source_target_shift=float(np.max(abs(ac*(mc-mn)))),original_physical_bank_specific_error=float(np.max(abs(bank_pre))),native_source_bank_specific_error=float(np.max(abs(bank_native))),cap=cap))
    source_error=totals['source_native']-totals['source_pre'];source_bound=crit['bank_relative_eps']*eps*max(abs(totals['source_pre']),LD(1));flags['mechanical_source_credit']=abs(source_error)<=source_bound
    flags['positive_reservoirs']=bool(np.all(b['tke'][r][:,:,:,t1]>=0) and np.all(b['research_background_energy']>=0))
    energy_residual=friction_ke+extra_ke+totals['mix_PE']+totals['adv_PE']+totals['delta_E']+totals['delta_B']+totals['heat']-totals['boundary']
    decomposition=energy_residual-(friction_ke+totals['source_pre']+extra_ke+totals['adv_PE']+totals['mix_PE']-totals['boundary']-totals['work_reported']-totals['bank_defect'])
    # Identity sign: bank_defect=Eold+S+transport-Eend-Wphysical-heat.
    check(abs(decomposition)<=LD(crit['PE_recovery_bound_J']),'independent full stage energy decomposition closes')
    check(flags['actual_source_spectral_replay'],'stored friction source reproduces actual TKEbank update')
    # Original500epsilon absolute-energy recovery scale, with resolved work explicit.
    global_bound=LD(0);direct_face_work=LD(0)
    for i in range(2,4):
        for j in range(2,4):
            volume=LD(a['area_t'][i,j])*h;wv=LD(a['area_t'][i,j])*width
            ke0=ke1=LD(0)
            for n,axis in [('u',0),('v',1)]:
                mask=a['maskU' if axis==0 else 'maskV'][i,j];vface=LD(a['area_'+n][i,j])*h*mask
                old_velocity=a[n][i,j,:,t0].astype(LD);new_velocity=b[n][i,j,:,t1].astype(LD)
                ke0+=rho/2*np.sum(old_velocity**2*vface);ke1+=rho/2*np.sum(new_velocity**2*vface)
                coefficient=(b['kappaM'][i,j,:3].astype(LD)+(b['kappaM'][i+1,j,:3] if axis==0 else b['kappaM'][i,j+1,:3]))/2
                midpoint=(old_velocity+friction[n][i,j])/2;gradient=np.diff(midpoint)/d[:3]
                direct_face_work+=rho*dt*np.sum(coefficient*gradient**2*mask[1:]*mask[:-1]*LD(a['area_'+n][i,j])*width[:3])
            pe0=rho*g*np.sum((-bt*(a['temp'][i,j,:,t0].astype(LD)-LD(constants['theta0']))+bs*(a['salt'][i,j,:,t0].astype(LD)-LD(constants['S0'])))*volume*a['zt'].astype(LD))
            pe1=rho*g*np.sum((-bt*(b['temp'][i,j,:,t1].astype(LD)-LD(constants['theta0']))+bs*(b['salt'][i,j,:,t1].astype(LD)-LD(constants['S0'])))*volume*a['zt'].astype(LD))
            e0=rho*np.sum(a['tke'][i,j,:,t0].astype(LD)*wv);e1=rho*np.sum(b['tke'][i,j,:,t1].astype(LD)*wv)
            bg0=rho*np.sum(a['research_background_energy'][i,j].astype(LD)*wv);bg1=rho*np.sum(b['research_background_energy'][i,j].astype(LD)*wv)
            source_j=rho*dt*np.sum(spre[i,j]*wv);work_j=rho*dt*np.sum((b['P_diss_v'][i,j].astype(LD)-b['research_background_work'][i,j].astype(LD))*wv)
            heat_j=rho*dt*np.sum(b['tke_diss'][i,j].astype(LD)*wv);bgwork_j=rho*dt*np.sum(b['research_background_work'][i,j].astype(LD)*wv)
            boundary_j=-rho*g*bt*LD(a['zt'][-1])*dt*LD(a['forc_temp_surface'][i,j])*LD(a['area_t'][i,j])
            global_bound+=500*eps*(abs(ke0)+abs(ke1)+abs(pe0)+abs(pe1)+abs(e0)+abs(e1)+abs(source_j)+abs(work_j)+abs(heat_j)+abs(bg0)+abs(bg1)+abs(bgwork_j)+abs(boundary_j)+1)
    global_bound+=500*eps*(abs(extra_ke)+abs(totals['adv_PE']))
    reduced_energy=energy_residual-extra_ke-totals['adv_PE']
    flags['global_stage_energy']=abs(reduced_energy)<=global_bound
    flags['global_CN_kinetic_source']=abs(friction_ke+totals['source_pre'])<=global_bound
    flags['direct_face_to_W_source']=abs(direct_face_work-totals['source_pre'])<=crit['bank_relative_eps']*eps*max(abs(direct_face_work),LD(1))
    result.update(global_energy_recovery_bound_J=float(global_bound),global_energy_after_resolved_work_J=float(reduced_energy),direct_face_stress_work_J=float(direct_face_work),face_to_W_source_error_J=float(direct_face_work-totals['source_pre']))
    flags={name:bool(value) for name,value in flags.items()}
    passed=all(flags.values())
    transform=json.loads(checked(primary['source_change']).read_text());text=checked(transform['variant']).read_text()
    for edit in reversed(transform['changes']):
        check(text.count(edit['variant'])==1,'declared V12predictor-stage change');text=text.replace(edit['variant'],edit['original'])
    check(text==checked(transform['original']).read_text(),'all other V11physical and derivative equations preserved')
    div=(a['u'][2:4,2:4].astype(LD)-a['u'][1:3,2:4].astype(LD))/(a['cost'][None,2:4,None,None]*a['dxt'][2:4,None,None,None])
    div+=(a['cosu'][None,2:4,None,None]*a['v'][2:4,2:4].astype(LD)-a['cosu'][None,1:3,None,None]*a['v'][2:4,1:3].astype(LD))/(a['cost'][None,2:4,None,None]*a['dyt'][None,2:4,None,None])
    ww=a['w'][r].astype(LD);dw=np.concatenate((ww[:,:,:1],np.diff(ww,axis=2)),axis=2)/h[None,None,:,None]
    check(np.max(abs(div+dw))<=500*eps*np.max(abs(div)+abs(dw)),'independent incoming continuity')
    incoming_surface_rate=(a['psi'][r][:,:,t0].astype(LD)-a['psi'][r][:,:,tm].astype(LD))/(g*dt)
    check(np.max(abs(ww[:,:,-1,t0]-incoming_surface_rate))<=500*eps*np.max(abs(ww[:,:,:,t0])),'incoming native free-surface kinematics')
    check(np.array_equal(a['u'][-2:],a['u'][2:4]) and np.array_equal(a['u'][:2],a['u'][-4:-2]),'periodic incoming Uhalos')
    check(np.array_equal(a['w'][-2:],a['w'][2:4]) and np.array_equal(a['w'][1],a['w'][-3]),'periodic updated Wregion')
    unused_w_error=float(np.max(abs(a['w'][0]-a['w'][-4])))
    advection_errors={}
    # Native second-order tracer transport consumes interior Wonly, with U/Vface halos.
    check(not s['enable_superbee_advection'],'declared centered tracer advection')
    for name in ('temp','salt'):
        theta=a[name][...,t0].astype(LD);u=a['u'][...,t0].astype(LD);v=a['v'][...,t0].astype(LD);w=a['w'][...,t0].astype(LD)
        fx=.5*(theta[1:4,2:4]+theta[2:5,2:4])*u[1:4,2:4]*a['maskU'][1:4,2:4]
        fy=.5*(theta[2:4,1:4]+theta[2:4,2:5])*v[2:4,1:4]*a['maskV'][2:4,1:4]*a['cosu'][None,1:4,None]
        fz=np.zeros((2,2,4),dtype=LD);fz[...,:3]=.5*(theta[2:4,2:4,:3]+theta[2:4,2:4,1:])*w[2:4,2:4,:3]*a['maskW'][2:4,2:4,:3]
        tendency=-(fx[1:]-fx[:-1])/(a['cost'][None,2:4,None]*a['dxt'][2:4,None,None])-(fy[:,1:]-fy[:,:-1])/(a['cost'][None,2:4,None]*a['dyt'][None,2:4,None])
        tendency-=np.concatenate((fz[...,:1],np.diff(fz,axis=-1)),axis=-1)/h
        tendency*=a['maskT'][r]
        actual=b['d'+name][r][:,:,:,t0].astype(LD);advection_errors[name]=float(np.max(abs(tendency-actual)))
        check(np.allclose(tendency,actual,rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'independent active tracer advection')
    # Reconstruct the actually consumed Wvalues from finite-volume continuity at the endpoint too.
    div_end=(b['u'][2:4,2:4].astype(LD)-b['u'][1:3,2:4].astype(LD))/(b['cost'][None,2:4,None,None]*b['dxt'][2:4,None,None,None])
    div_end+=(b['cosu'][None,2:4,None,None]*b['v'][2:4,2:4].astype(LD)-b['cosu'][None,1:3,None,None]*b['v'][2:4,1:3].astype(LD))/(b['cost'][None,2:4,None,None]*b['dyt'][None,2:4,None,None])
    w_end=b['w'][r].astype(LD);dw_end=np.concatenate((w_end[:,:,:1],np.diff(w_end,axis=2)),axis=2)/h[None,None,:,None]
    check(np.max(abs(div_end+dw_end))<=500*eps*np.max(abs(div_end)+abs(dw_end)),'independent endpoint continuity')
    surface_rate=(b['psi'][r][:,:,t1].astype(LD)-a['psi'][r][:,:,t0].astype(LD))/(g*dt)
    surface_error=float(np.max(abs(w_end[:,:,-1,t1]-surface_rate)));surface_bound=float(500*eps*np.max(abs(w_end[:,:,:,t1])))
    check(surface_error<=surface_bound,'endpoint native free-surface kinematics')
    area=a['area_t'][r].astype(LD);surface_volume_rate=np.sum(w_end[:,:,-1,t1]*area)
    check(abs(surface_volume_rate)<=500*eps*np.sum(abs(w_end[:,:,-1,t1]*area)),'closed total surface volume')
    surface_pe=rho/(2*g)*np.sum((b['psi'][r][:,:,t1].astype(LD)**2-a['psi'][r][:,:,t0].astype(LD)**2)*area)
    check(abs(surface_pe)<=global_bound,'surface PEincrement within original recovery bound')
    result.update(free_surface_equation_error_m_s=surface_error,free_surface_equation_bound_m_s=surface_bound,surface_volume_rate_m3_s=float(surface_volume_rate),free_surface_PE_change_J=float(surface_pe),global_energy_including_surface_after_resolved_work_J=float(reduced_energy+surface_pe))
    result.update(unused_outer_W_halo_error_m_s=unused_w_error,independent_tracer_advection_maximum_errors=advection_errors,endpoint_continuity_residual=float(np.max(abs(div_end+dw_end))))
    inventory=[]
    for n in ('temp','salt'):
        mixing=LD(0);old_total=LD(0);new_total=LD(0);predicted_total=LD(0);forcing=LD(0)
        for i in range(2,4):
            for j in range(2,4):
                volume=LD(a['area_t'][i,j])*h;oldv=a[n][i,j,:,t0].astype(LD);newv=b[n][i,j,:,t1].astype(LD);prev=predicted[n][i,j]
                force=dt*LD(a['forc_'+n+'_surface'][i,j])*LD(a['area_t'][i,j])
                residual=np.sum((newv-prev)*volume)-force
                check(abs(residual)<=LD(crit['inventory_relative'])*max(1,abs(np.sum(prev*volume))),'mixing-stage forced tracer inventory')
                old_total+=np.sum(oldv*volume);new_total+=np.sum(newv*volume);predicted_total+=np.sum(prev*volume);forcing+=force
        check(abs(predicted_total-old_total)<=LD(crit['inventory_relative'])*max(1,abs(old_total)),'closed resolved-advection tracer inventory')
        check(abs(new_total-old_total-forcing)<=LD(crit['inventory_relative'])*max(1,abs(old_total)),'global forced tracer inventory')
        inventory.append(dict(tracer=n,advection_residual=float(predicted_total-old_total),global_residual=float(new_total-old_total-forcing)))
    actual_predictor_change=max(float(np.max(abs(predicted[n][r]-a[n][r][:,:,:,t0]))) for n in ('temp','salt'))
    check(actual_predictor_change>1e-7,'resolved tracer predictor discriminator')
    result.update(initial_continuity_residual=float(np.max(abs(div+dw))),maximum_predictor_change=actual_predictor_change,tracer_inventory_checks=inventory,source_change=primary['source_change'])
    failed=json.loads(checked(primary['counterexample']).read_text());old_initial,old_endpoint=read(failed['initial']),read(failed['endpoint'])
    check(a.keys()==old_initial.keys() and all(np.array_equal(a[n],old_initial[n]) for n in a),'exact same complete failed input')
    changed=[n for n in b if not np.array_equal(b[n],old_endpoint[n])]
    check(changed==['research_background_energy'],'only background-bank endpoint field changes')
    check(np.array_equal(b['research_background_energy'][r],old_endpoint['research_background_energy'][r]),'every physical background-bank cell bitwise unchanged')
    check(np.array_equal(b['research_background_energy'][-2:],b['research_background_energy'][2:4]) and np.array_equal(b['research_background_energy'][:2],b['research_background_energy'][-4:-2]),'background-bank endpoint copies exactly periodic')
    expected=old_endpoint['research_background_energy'].copy();expected[-2:]=expected[2:4];expected[:2]=expected[-4:-2]
    check(np.array_equal(b['research_background_energy'],expected),'endpoint bank is exactly oldphysical debit with cyclic copies')
    result.update(changed_endpoint_fields=changed,other149fields_bitwise_exact=True,all_physical_cells_bitwise_exact=True)
    result.update(status='verified',stage_composition_admitted=passed,gates=flags,predictor_maximum_errors=predict_errors,momentum_update_maximum_errors=momentum_errors,
        energy_J={k:float(v) for k,v in totals.items()},extra_resolved_kinetic_work_J=float(extra_ke),friction_kinetic_change_J=float(friction_ke),friction_stress_residual_J=float(friction_ke+totals['source_pre']),
        native_extra_TKE_source_J=float(source_error),mechanical_source_credit_bound_J=float(source_bound),periodic_extra_TKE_source_J=float(totals['source_periodic']-totals['source_pre']),
        global_energy_residual_J=float(energy_residual),decomposition_residual_J=float(decomposition),
        decision='Composition passes this saved stage; any next continuation remains bounded and separately checked.' if passed else 'Stop continuation. Saved stage decomposition identifies mismatched source/stratification before any more products or trajectory.',
        scope='Same-input V13periodic-bank repair of second successive stage; independent continuity/ABhistory/denseCN/stage moments and original physical/work/inventory gates. All actual work/rates use independently recovered pre/post-mixing stratification. Old incoming-tracer root trial retained as a counterfactual. No default/global claim.')

try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START);OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','stage_composition_admitted','gates','native_extra_TKE_source_J','mechanical_source_credit_bound_J','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
