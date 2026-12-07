"""Independent staged and constrained tangent identities from captured arrays."""
import numpy as np
from symmetric_saved_reference_v2 import half
from quadratic_thermodynamics_v1 import stratification as nonlinear_stratification,THETA0


def verify_stage(a,da,b,db,s,cn,criteria):
    ld=np.longdouble;r=(slice(2,-2),slice(2,-2));tau,t1=int(a['tau']),int(b['tau'])
    h=1e-20;dt=ld(s['dt_mom']);rho=ld(s['rho_0']);eps=ld(np.finfo(float).eps)
    for name in ('area_t','dzt','dzw','dxt','dyt','cost','cosu','time'):
        assert np.all(da[name]==0),'fixed control geometry/clock '+name
    ca={name:(value.astype(complex)+1j*h*da[name] if np.issubdtype(value.dtype,np.floating) else value.copy()) for name,value in a.items()}
    pre,_=half(ca,s,ca['temp'][...,tau],ca['salt'][...,tau])
    ck=b['kappaM'][r].astype(complex)+1j*h*db['kappaM'][r]
    extra=b['research_background_kappa'][r].astype(complex)+1j*h*db['research_background_kappa'][r]
    def stratification(temp,salt,d):
        n=nonlinear_stratification(temp,salt,d,s)
        return np.concatenate((n,n[...,-1:]),axis=-1)
    def mix(fields,k,background,geometry):
        temp=cn(fields['temp'][r],k+background,geometry['dzt'],geometry['dzw'],s['dt_mom'],geometry['forc_temp_surface'][r])
        offset=fields['salt'][r][...,:1]
        salt=cn(fields['salt'][r]-offset,k+background,geometry['dzt'],geometry['dzw'],s['dt_mom'],geometry['forc_salt_surface'][r])+offset
        npre=stratification(fields['temp'][r],fields['salt'][r],geometry['dzw'])
        nmid=.5*(npre+stratification(temp,salt,geometry['dzw']))
        return temp,salt,nmid
    temp,salt,nmid=mix(pre,ck,extra,ca)
    mixed={name:pre[name].copy() for name in ('temp','salt')};mixed['temp'][r]=temp;mixed['salt'][r]=salt
    for name in mixed:
        mixed[name][:2]=mixed[name][-4:-2];mixed[name][-2:]=mixed[name][2:4]
    final,_=half(ca,s,mixed['temp'],mixed['salt'])
    ratios={}
    def compare(name,actual,expected):
        bound=criteria['FD_absolute']+criteria['FD_relative']*np.linalg.norm(expected)
        ratio=float(np.linalg.norm(actual-expected)/bound);ratios[name]=ratio
        assert ratio<=1,name
    for label,expected in [('premix',pre),('postmix',mixed),('endpoint',final)]:
        for name in ('temp','salt'):
            field='research_capped_'+label+'_'+name if label!='endpoint' else name
            actual=db[field][r];actual=actual[...,t1] if label=='endpoint' else actual
            compare(label+'_'+name,actual,expected[name][r].imag/h)
    compare('mixing_midpoint_N',db['research_capped_nmid'][r],nmid.imag/h)
    midpoint_temp=.5*(pre['temp'][r]+temp)
    total_k=ck+extra
    integral_t=-ca['zt']*(-s['rho_0']*(1.67e-4+1e-5*(midpoint_temp-THETA0)))
    integral_s=np.broadcast_to(-ca['zt']*s['rho_0']*.78e-3,midpoint_temp.shape)
    flux_t=total_k[...,:-1]*np.diff(midpoint_temp,axis=-1)/ca['dzw'][:-1]
    midpoint_salt=.5*(pre['salt'][r]+salt)
    flux_s=total_k[...,:-1]*np.diff(midpoint_salt,axis=-1)/ca['dzw'][:-1]
    enthalpy_rate=np.zeros_like(total_k)
    enthalpy_rate[...,:-1]=s['grav']/s['rho_0']*(flux_t*np.diff(integral_t,axis=-1)+flux_s*np.diff(integral_s,axis=-1))/ca['dzw'][:-1]
    conversion=enthalpy_rate-total_k*nmid
    conversion[...,-1]=0
    compare('centered_nonlinear_conversion',db['P_diss_nonlin'][r],conversion.imag/h)
    boundary=s['grav']*ca['zt'][-1]*s['rho_0']*((-1.67e-4-1e-5*(midpoint_temp[...,-1]-THETA0))*ca['forc_temp_surface'][r]+.78e-3*ca['forc_salt_surface'][r])
    compare('centered_surface_boundary',db['research_boundary_pe_flux'][r],boundary.imag/h)


    ku=.5*(ck+np.roll(ck,-1,axis=0));kv=np.zeros_like(ck);kv[:,:-1]=.5*(ck[:,:-1]+ck[:,1:])
    incoming_u=ca['u'][r][...,tau];incoming_v=ca['v'][r][...,tau]
    stage_u=cn(incoming_u,ku,ca['dzt'],ca['dzw'],s['dt_mom'])
    stage_v=cn(incoming_v,kv,ca['dzt'],ca['dzw'],s['dt_mom'])
    compare('friction_stage_u',db['research_capped_stage_u'][r],stage_u.imag/h)
    compare('friction_stage_v',db['research_capped_stage_v'][r],stage_v.imag/h)
    gu=np.diff(.5*(incoming_u+stage_u),axis=-1)/ca['dzw'][:-1]
    gv=np.diff(.5*(incoming_v+stage_v),axis=-1)/ca['dzw'][:-1]
    su=np.concatenate((ku[...,:-1]*gu**2,np.zeros(ku.shape[:-1]+(1,),dtype=complex)),axis=-1)
    sv=np.concatenate((kv[...,:-1]*gv**2,np.zeros(kv.shape[:-1]+(1,),dtype=complex)),axis=-1)*ca['maskV'][r]
    south=np.concatenate((np.zeros_like(sv[:,:1]),sv[:,:-1]),axis=1)
    production=.5*(su+np.roll(su,1,axis=0)+sv+south)
    compare('midpoint_friction_source',db['K_diss_v'][r],production.imag/h)
    # The physical work and energy equations include the incoming propagated tangent.
    width=a['dzw'].astype(ld).copy();width[-1]/=2;volume=a['area_t'][r][...,None].astype(ld)*width
    k=b['kappaM'][r].astype(ld);dk=db['kappaM'][r].astype(ld)
    n=b['research_capped_nmid'][r].astype(ld).copy();dn=db['research_capped_nmid'][r].astype(ld).copy();n[...,-1]=0;dn[...,-1]=0
    dwork=dt*(dk*n+k*dn);work_derivative=rho*np.sum(dwork*volume)
    dtarget=db['research_capped_mean_kappa'][r].astype(ld)
    implicit=float(np.max(abs(dk-dtarget))/max(ld('1e-30'),np.max(abs(dk))))
    assert implicit<=1e-12,'actual implicit tangent residual'
    mean=b['research_capped_mean_energy'][r].astype(ld);dmean=db['research_capped_mean_energy'][r].astype(ld)
    flow=(dt*(db['research_capped_transport'].astype(ld)@mean.ravel()+b['research_capped_transport'].astype(ld)@dmean.ravel())).reshape(k.shape)
    cell_terms=[da['tke'][r][...,tau].astype(ld),dt*db['K_diss_v'][r].astype(ld),flow,-db['tke'][r][...,t1].astype(ld),-dwork,-dt*db['research_capped_mean_heat'][r].astype(ld)]
    residual=sum(cell_terms);scale=np.max(sum(abs(v) for v in cell_terms))
    local_ratio=float(np.max(abs(residual))/(500*eps*max(ld('1e-30'),scale)))
    assert local_ratio<=1,'original local differentiated physical bank'
    global_terms=[rho*np.sum(v*volume) for v in cell_terms];global_residual=sum(global_terms);global_bound=500*eps*(sum(abs(v) for v in global_terms)+1)
    assert abs(global_residual)<=global_bound,'original global directional energy identity'
    bg=b['research_background_kappa'][r].astype(ld);dbg=db['research_background_kappa'][r].astype(ld)
    bgterms=[db['research_background_energy'][r].astype(ld),-da['research_background_energy'][r].astype(ld),dt*(dbg*n+bg*dn)]
    bgresidual=sum(bgterms);bgscale=np.max(sum(abs(v) for v in bgterms))
    bg_ratio=float(np.max(abs(bgresidual))/(500*eps*max(ld('1e-30'),bgscale)))
    assert bg_ratio<=1,'original differentiated background bank'
    # Check the scalar implicit funding derivative independently of native AD.
    alpha=b['research_background_factor'][r];dalpha=db['research_background_factor'][r];active=alpha<1
    assert np.all(dalpha[~active]==0),'ample fractions are constant'
    real_extra=b['research_background_kappa'][r].astype(complex)
    _,_,parameter_n=mix(pre,ck,real_extra,ca)
    parameter_work=s['dt_mom']*real_extra*parameter_n
    real_pre={name:pre[name].real.astype(complex) for name in ('temp','salt')}
    real_geometry={name:(value.real.astype(complex) if np.issubdtype(value.dtype,np.floating) else value.copy()) for name,value in a.items()}
    nominal=np.ones_like(real_extra)*2e-5;nominal[...,-1]=0
    alpha_extra=real_extra+1j*h*nominal
    _,_,alpha_n=mix(real_pre,b['kappaM'][r].astype(complex),alpha_extra,real_geometry)
    alpha_work=s['dt_mom']*alpha_extra*alpha_n
    derivative_parameter=parameter_work.imag/h;derivative_alpha=alpha_work.imag/h
    store=b['research_background_energy'][r][...,:3];ordered=np.sort(store,axis=-1);gap=ordered[...,1]-ordered[...,0]
    index=np.argmin(store,axis=-1);selected=lambda values:np.take_along_axis(values[...,:3],index[...,None],axis=-1)[...,0]
    expected_alpha=np.zeros_like(alpha)
    if np.any(active):
        scale_store=np.max(a['research_background_energy'][r][...,:3],axis=-1)
        assert np.all(gap[active]>500*np.finfo(float).eps*scale_store[active]),'unique active funding interface'
        slope=selected(derivative_alpha)
        assert np.all(slope[active]>0),'nonzero funding derivative'
        expected_alpha[active]=(selected(da['research_background_energy'][r])-selected(derivative_parameter))[active]/slope[active]
    compare('implicit_funding_fraction',dalpha,expected_alpha)
    return dict(physical_work_derivative_J=float(work_derivative),implicit_tangent_residual=implicit,local_directional_energy_error_to_bound=local_ratio,directional_energy_residual_J=float(global_residual),directional_energy_bound_J=float(global_bound),background_directional_error_to_bound=bg_ratio,independent_directional_error_to_tolerance=ratios,active_funding_columns=int(np.sum(active)),minimum_active_interface_gap=float(gap[active].min()) if np.any(active) else None,funding_fraction_tangent_min=float(dalpha.min()),funding_fraction_tangent_max=float(dalpha.max()))
