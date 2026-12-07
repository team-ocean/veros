"""Capped full64x4x4 research caller with native CN and finite background stores."""
import hashlib
from pathlib import Path


def reference(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def install(iterations=32,coarse_iterations=512,background_diffusivity=2e-5):
    import jax
    import jax.numpy as jnp
    from veros import KernelOutput,veros_kernel
    from veros.core import density,friction,numerics,thermodynamics,tke,utilities
    from veros.core.operators import at,numpy as npx,update
    from native_capped_full_moments_v3 import capped_energy,transport_generator

    assert iterations==32 and coarse_iterations==512 and background_diffusivity==2e-5

    def scope(state):
        s=state.settings
        assert s.nx==64 and s.ny==4 and s.nz==4 and s.enable_cyclic_x and not s.coord_degree
        assert s.eq_of_state_type==2 and not s.enable_partial_cells
        assert s.enable_implicit_vert_friction and not s.enable_explicit_vert_friction
        assert s.enable_tke and not s.enable_eke and not s.enable_idemix
        assert not s.enable_Prandtl_tke and s.Prandtl_tke0==1.
        assert s.dt_mom==s.dt_tracer and s.kappaH_min==s.kappaM_min==0
        assert not s.enable_kappaH_profile and s.tke_mxl_choice==1
        assert not s.enable_tempsalt_sources and not s.enable_momentum_sources
        assert not s.enable_neutral_diffusion and not s.enable_skew_diffusion
        assert not s.enable_hor_diffusion and not s.enable_biharmonic_mixing
        assert not s.enable_TEM_friction and not s.enable_hor_friction
        assert s.alpha_tke in (0.,1.) and s.dt_mom<=14.0625 and not s.enable_tke_hor_diffusion
        assert not s.enable_tke_superbee_advection and not s.enable_tke_upwind_advection

    def cn(state,old,kappa,mask,surface=None):
        """Native masked tridiagonal solve with a centered flux RHS."""
        vs,s=state.variables,state.settings
        delta=npx.zeros_like(old)
        delta=update(delta,at[...,:-1],.5*s.dt_mom*kappa[...,:-1]/vs.dzw[:-1]*mask[...,1:]*mask[...,:-1])
        lower=npx.zeros_like(old);upper=npx.zeros_like(old)
        lower=update(lower,at[...,1:],-delta[...,:-1]/vs.dzt[1:])
        upper=update(upper,at[...,:-1],-delta[...,:-1]/vs.dzt[:-1])
        diagonal=1-lower-upper
        flux=delta[...,:-1]*(old[...,1:]-old[...,:-1])
        rhs=update(old,at[...,:-1],old[...,:-1]+flux/vs.dzt[:-1])
        rhs=update(rhs,at[...,1:],rhs[...,1:]-flux/vs.dzt[1:])
        if surface is not None:
            rhs=update(rhs,at[...,-1],rhs[...,-1]+s.dt_tracer*surface/vs.dzt[-1])
        kbot=npx.where(mask[...,0],1,0)
        _,water,edge=utilities.create_water_masks(kbot,s.nz)
        sol=utilities.solve_implicit(lower,diagonal,upper,rhs,water,b_edge=1+delta/vs.dzt,edge_mask=edge)
        return npx.where(mask,sol,old)

    def cn_salt(state,old,kappa,mask,surface=None):
        """Preserve the constant tracer mode by solving a column anomaly."""
        reference=old[...,:1]
        return cn(state,old-reference,kappa,mask,surface)+reference

    def staggered(kappa):
        ku=npx.zeros_like(kappa);kv=npx.zeros_like(kappa)
        ku=update(ku,at[:-1],.5*(kappa[:-1]+kappa[1:]))
        kv=update(kv,at[:,:-1],.5*(kappa[:,:-1]+kappa[:,1:]))
        return ku,kv

    def source(state,u,v,kappa):
        vs=state.variables
        ku,kv=staggered(kappa)
        total=npx.zeros_like(kappa)
        for grid,velocity,coefficient,mask in (('U',u,ku,vs.maskU),('V',v,kv,vs.maskV)):
            diss=npx.zeros_like(kappa)
            gradient=(velocity[1:-2,1:-2,1:]-velocity[1:-2,1:-2,:-1])/vs.dzw[:-1]
            diss=update(diss,at[1:-2,1:-2,:-1],coefficient[1:-2,1:-2,:-1]*gradient**2*mask[1:-2,1:-2,1:]*mask[1:-2,1:-2,:-1])
            total=total+(numerics.ugrid_to_tgrid(state,diss) if grid=='U' else numerics.vgrid_to_tgrid(state,diss))
        return total

    def production_operator(state,u,v):
        vs=state.variables;count=state.settings.nx*state.settings.ny*state.settings.nz
        interior=(slice(2,-2),slice(2,-2),slice(None))
        def column(values):
            kappa=utilities.enforce_boundaries(update(npx.zeros_like(vs.kappaM),at[interior],values.reshape(state.settings.nx,state.settings.ny,state.settings.nz)),True)
            return source(state,u,v,kappa)[interior].reshape(count)
        return jax.vmap(column)(jnp.eye(count,dtype=vs.kappaM.dtype)).T

    @veros_kernel
    def physical_shear(state):
        vs=state.variables
        return source(state,.5*(vs.u[...,vs.tau]+vs.u[...,vs.taup1]),
                      .5*(vs.v[...,vs.tau]+vs.v[...,vs.taup1]),vs.kappaM)

    def rates(state,nmid):
        vs,s=state.variables,state.settings
        safe=npx.where(vs.maskW,nmid,1.)
        a=s.c_k*npx.sqrt(2/safe)
        gamma=s.c_eps*npx.sqrt(safe/2)
        loss=gamma+update(a*safe,at[...,-1],0.)
        return a,gamma,loss

    def stratification(state,temp,salt):
        vs,s=state.variables,state.settings
        rho=density.get_rho(state,salt,temp,npx.abs(vs.zt))
        buoyancy=-s.grav/s.rho_0*(rho[...,1:]-rho[...,:-1])/vs.dzw[:-1]*vs.maskW[...,:-1]
        return npx.concatenate((buoyancy,buoyancy[...,-1:]),axis=-1)

    def half_transport(state,temp,salt,diagnostics=False):
        vs,s=state.variables,state.settings
        interval=.5*s.dt_tracer
        def stage(field):
            middle=utilities.enforce_boundaries(field+.5*interval*thermodynamics.advect_tracer(state,field),True)
            tendency=thermodynamics.advect_tracer(state,middle)
            endpoint=utilities.enforce_boundaries(field+interval*tendency,True)
            return middle,tendency,endpoint
        mt,dt,temp_end=stage(temp);ms,ds,salt_end=stage(salt)
        if not diagnostics:
            return temp_end,salt_end
        # Evaluate the native enthalpy/advection residual at the actual RK stage.
        from veros.core import diffusion
        from veros.distributed import global_sum
        enthalpy=density.get_dyn_enthalpy(state,ms,mt,npx.abs(vs.zt))*vs.maskT
        dHd=thermodynamics.advect_tracer(state,enthalpy)
        integral_t=density.get_int_drhodT(state,ms,mt,npx.abs(vs.zt))
        integral_s=density.get_int_drhodS(state,ms,mt,npx.abs(vs.zt))
        diss=s.grav/s.rho_0*(-integral_t*dt-integral_s*ds)-dHd
        rho=density.get_rho(state,ms,mt,npx.abs(vs.zt))*vs.maskT
        vertical=.25*s.grav/s.rho_0*vs.w[...,:-1,vs.tau]*(rho[...,:-1]+rho[...,1:])*vs.dzw[:-1]
        diss=update(diss,at[...,:-1],diss[...,:-1]-vertical/vs.dzt[:-1])
        diss=update(diss,at[...,1:],diss[...,1:]-vertical/vs.dzt[1:])
        diss_w=diffusion.dissipation_on_wgrid(state,diss,vs.kbot)
        width=vs.dzw.at[-1].multiply(.5)
        amount=global_sum(npx.sum(vs.area_t[2:-2,2:-2,None]*diss_w[2:-2,2:-2]*width*vs.maskW[2:-2,2:-2]))
        support=vs.tke[...,vs.tau]>0
        support=update(support,at[...,-1],vs.maskW[...,-1])
        measure=global_sum(npx.sum(vs.area_t[2:-2,2:-2,None]*width*support[2:-2,2:-2]*vs.maskW[2:-2,2:-2]))
        redistributed=npx.where(support,amount/measure,0.)*vs.maskW
        return temp_end,salt_end,dHd,redistributed

    def predicted_tracers(state):
        vs=state.variables
        temp,salt=half_transport(state,vs.temp[...,vs.tau],vs.salt[...,vs.tau])
        return temp,salt,stratification(state,temp,salt)

    @veros_kernel
    def symmetric_premix(state):
        vs,s=state.variables,state.settings
        temp,salt,dHd,diss=half_transport(state,vs.temp[...,vs.tau],vs.salt[...,vs.tau],True)
        return KernelOutput(temp=update(vs.temp,at[...,vs.taup1],temp),salt=update(vs.salt,at[...,vs.taup1],salt),
            dtemp=update(vs.dtemp,at[...,vs.tau],2*(temp-vs.temp[...,vs.tau])/s.dt_tracer),
            dsalt=update(vs.dsalt,at[...,vs.tau],2*(salt-vs.salt[...,vs.tau])/s.dt_tracer),
            dHd=update(vs.dHd,at[...,vs.tau],dHd),P_diss_adv=diss)

    def background(state,turbulent,pre_temp,pre_salt,npre):
        vs,s=state.variables,state.settings
        available=vs.research_background_energy

        def trial(factor):
            extra=background_diffusivity*factor[...,None]*vs.maskW
            extra=update(extra,at[...,-1],0.)
            total=turbulent+extra
            temp=cn(state,pre_temp,total,vs.maskT,vs.forc_temp_surface)
            salt=cn_salt(state,pre_salt,total,vs.maskT,vs.forc_salt_surface)
            rho=density.get_rho(state,salt,temp,npx.abs(vs.zt))
            buoyancy=-s.grav/s.rho_0*(rho[...,1:]-rho[...,:-1])/vs.dzw[:-1]*vs.maskW[...,:-1]
            nnew=update(vs.Nsqr[...,vs.tau],at[...,:-1],buoyancy)
            nnew=update(nnew,at[...,-1],buoyancy[...,-1])
            work=s.dt_mom*extra*.5*(npre+nnew)
            return work,total,extra,nnew

        full=trial(npx.ones_like(available[...,0]))[0]
        funded=npx.all(full[...,:-1]<=available[...,:-1],axis=-1)
        def bisect(_,bounds):
            lower,upper=bounds;middle=.5*(lower+upper)
            work=trial(middle)[0]
            feasible=npx.all(work[...,:-1]<=available[...,:-1],axis=-1)
            return npx.where(feasible,middle,lower),npx.where(feasible,upper,middle)
        zero=npx.zeros_like(available[...,0]);one=npx.ones_like(zero)
        scale=npx.max(available[...,:-1],axis=-1)
        scale=npx.where(scale>0,scale,1.)
        def constraint(factor):
            work=trial(factor)[0]
            margin=npx.max(work[...,:-1]-available[...,:-1],axis=-1)/scale
            return npx.where(funded,factor-1.,margin)
        def select(function,initial):
            lower,upper=jax.lax.fori_loop(0,48,bisect,(zero,one))
            work=trial(lower)[0]
            relative_slack=npx.where(available>0,(available-work)/npx.where(available>0,available,1.),0.)
            unresolved=(~funded)&(npx.min(relative_slack[...,:-1],axis=-1)>500*npx.finfo(available.dtype).eps)
            # Preserve resolved columns and refine active-bank exhaustion where needed.
            def refine(bounds):
                lower,upper=bounds
                nzero=trial(zero)[3]
                capacity=s.dt_mom*background_diffusivity*.5*(npre+nzero)
                ratio=npx.where(capacity>0,available/npx.where(capacity>0,capacity,1.),npx.inf)
                estimate=npx.min(ratio[...,:-1],axis=-1)
                candidate=npx.minimum(upper,npx.maximum(lower,2*estimate))
                candidate_work=trial(candidate)[0]
                infeasible=~npx.all(candidate_work[...,:-1]<=available[...,:-1],axis=-1)
                relative_upper=npx.where(infeasible,candidate,upper)
                return jax.lax.fori_loop(0,48,bisect,(lower,relative_upper))
            refined,_=jax.lax.cond(npx.any(unresolved),refine,lambda bounds:bounds,(lower,upper))
            lower=npx.where(unresolved,refined,lower)*(1.-8*npx.finfo(available.dtype).eps)
            return npx.where(funded,1.,lower)
        factor=jax.lax.custom_root(constraint,one,select,
            lambda linear,rhs:rhs/linear(npx.ones_like(rhs)))
        work,total,extra,nnew=trial(factor)
        return total,extra,nnew,factor

    @veros_kernel
    def midpoint_friction(state):
        scope(state)
        vs,s=state.variables,state.settings
        pre_temp,pre_salt,npre=predicted_tracers(state)
        advection_matrix=transport_generator(state)
        nominal=vs.kappaM
        interior=(slice(2,-2),slice(2,-2),slice(None))

        def trial(coefficient):
            kappa=utilities.enforce_boundaries(update(nominal,at[interior],coefficient),True)
            total,extra,nnew,factor=background(state,kappa,pre_temp,pre_salt,npre)
            ku,kv=staggered(kappa)
            u=cn(state,vs.u[...,vs.tau],ku,vs.maskU)
            v=cn(state,vs.v[...,vs.tau],kv,vs.maskV)
            nmid=.5*(npre+nnew)
            production=source(state,.5*(vs.u[...,vs.tau]+u),.5*(vs.v[...,vs.tau]+v),kappa)
            production_matrix=production_operator(state,.5*(vs.u[...,vs.tau]+u),.5*(vs.v[...,vs.tau]+v))
            moments,operator=capped_energy(state,vs.tke[...,vs.tau],production,nmid,kappa,advection_matrix,production_matrix)
            target=moments['mean_viscosity']
            return target,kappa,u,v,production,total,extra,factor,moments,nmid,operator

        def residual(coefficient):
            return coefficient-trial(coefficient)[0]

        def fixed_point(function,initial):
            count=iterations if s.dt_mom<=14.0625 else coarse_iterations
            return jax.lax.fori_loop(0,count,lambda _,x:x-function(x),initial)

        def tangent_solve(linear,rhs):
            # Research-only bounded solve; no full-state derivative claim precedes residual validation.
            return jax.lax.fori_loop(0,16,lambda _,value:rhs+value-linear(value),rhs)

        coefficient=jax.lax.custom_root(residual,nominal[interior],fixed_point,tangent_solve)
        target,kappa,u,v,production,total,extra,factor,moments,nmid,operator=trial(coefficient)
        root_error=npx.max(npx.abs(coefficient-target)/npx.maximum(coefficient,target))
        return KernelOutput(u=update(vs.u,at[...,vs.taup1],u),v=update(vs.v,at[...,vs.taup1],v),
            du_mix=(u-vs.u[...,vs.tau])/s.dt_mom,dv_mix=(v-vs.v[...,vs.tau])/s.dt_mom,
            kappaM=kappa,kappaH=total,K_diss_v=production,
            research_background_kappa=extra,research_background_factor=factor,
            research_capped_premix_temp=pre_temp,research_capped_premix_salt=pre_salt,
            research_capped_npre=npre,research_capped_trial_nmid=nmid,
            research_capped_stage_u=u,research_capped_stage_v=v,
            research_capped_trial_kappa=utilities.enforce_boundaries(update(npx.zeros_like(vs.kappaM),at[interior],target),True),
            research_capped_root_residual=root_error)

    @veros_kernel
    def midpoint_vertmix(state):
        scope(state)
        vs,s=state.variables,state.settings
        before_t,before_s=vs.temp[...,vs.taup1],vs.salt[...,vs.taup1]
        mixed_t=utilities.enforce_boundaries(cn(state,before_t,vs.kappaH,vs.maskT,vs.forc_temp_surface),True)
        mixed_s=utilities.enforce_boundaries(cn_salt(state,before_s,vs.kappaH,vs.maskT,vs.forc_salt_surface),True)
        _,_,first_Hd,first_diss=half_transport(state,vs.temp[...,vs.tau],vs.salt[...,vs.tau],True)
        temp,salt,last_Hd,last_diss=half_transport(state,mixed_t,mixed_s,True)
        return KernelOutput(temp=update(vs.temp,at[...,vs.taup1],temp),salt=update(vs.salt,at[...,vs.taup1],salt),
            dtemp_vmix=(mixed_t-before_t)/s.dt_tracer,dsalt_vmix=(mixed_s-before_s)/s.dt_tracer,
            dtemp=update(vs.dtemp,at[...,vs.tau],(before_t-vs.temp[...,vs.tau]+temp-mixed_t)/s.dt_tracer),
            dsalt=update(vs.dsalt,at[...,vs.tau],(before_s-vs.salt[...,vs.tau]+salt-mixed_s)/s.dt_tracer),
            dHd=update(vs.dHd,at[...,vs.tau],.5*(first_Hd+last_Hd)),P_diss_adv=.5*(first_diss+last_diss),
            research_capped_postmix_temp=mixed_t,research_capped_postmix_salt=mixed_s,
            research_capped_postmix_n=stratification(state,mixed_t,mixed_s))

    @veros_kernel
    def midpoint_work(state):
        vs=state.variables
        _,_,npre=predicted_tracers(state)
        nmid=.5*(npre+vs.research_capped_postmix_n)
        work=update(vs.kappaH*nmid,at[...,-1],0.)*vs.maskW
        background_work=update(vs.research_background_kappa*nmid,at[...,-1],0.)*vs.maskW
        s=state.settings
        boundary=s.grav*vs.zt[-1]*(density.get_drhodT(state,vs.salt[...,-1,vs.taup1],vs.temp[...,-1,vs.taup1],npx.abs(vs.zt[-1]))*vs.forc_temp_surface+density.get_drhodS(state,vs.salt[...,-1,vs.taup1],vs.temp[...,-1,vs.taup1],npx.abs(vs.zt[-1]))*vs.forc_salt_surface)*vs.maskT[...,-1]
        mt=.5*(vs.research_capped_premix_temp+vs.research_capped_postmix_temp)
        ms=.5*(vs.research_capped_premix_salt+vs.research_capped_postmix_salt)
        integral_t=density.get_int_drhodT(state,ms,mt,npx.abs(vs.zt))
        integral_s=density.get_int_drhodS(state,ms,mt,npx.abs(vs.zt))
        flux_t=vs.kappaH[...,:-1]*npx.diff(mt,axis=-1)/vs.dzw[:-1]
        flux_s=vs.kappaH[...,:-1]*npx.diff(ms,axis=-1)/vs.dzw[:-1]
        total=npx.zeros_like(work)
        total=update(total,at[...,:-1],s.grav/s.rho_0*(flux_t*npx.diff(integral_t,axis=-1)+flux_s*npx.diff(integral_s,axis=-1))/vs.dzw[:-1])
        conversion=(total-work)*vs.maskW
        return KernelOutput(P_diss_v=work,P_diss_nonlin=conversion,
            research_background_work=background_work,research_boundary_pe_flux=boundary)

    @veros_kernel
    def midpoint_banks(state):
        scope(state)
        vs,s=state.variables,state.settings
        _,_,npre=predicted_tracers(state)
        nmid=.5*(npre+vs.research_capped_postmix_n)
        production_matrix=production_operator(state,.5*(vs.u[...,vs.tau]+vs.research_capped_stage_u),.5*(vs.v[...,vs.tau]+vs.research_capped_stage_v))
        moments,operator=capped_energy(state,vs.tke[...,vs.tau],vs.K_diss_v,nmid,vs.kappaM,transport_generator(state),production_matrix)
        interior=(slice(2,-2),slice(2,-2),slice(None))
        def expand(value):
            return utilities.enforce_boundaries(update(npx.zeros_like(vs.kappaM),at[interior],value),True)
        endpoint=expand(moments['endpoint']);mean=expand(moments['mean_energy']);viscosity=expand(moments['mean_viscosity']);heat=expand(moments['mean_heat'])
        return KernelOutput(tke=update(vs.tke,at[...,vs.taup1],npx.where(vs.maskW,endpoint,vs.tke[...,vs.taup1])),
            tke_diss=heat*vs.maskW,tke_surf_corr=npx.zeros_like(vs.tke_surf_corr),
            research_background_energy=utilities.enforce_boundaries(vs.research_background_energy-s.dt_mom*vs.research_background_work,True),
            research_capped_mean_energy=mean,research_capped_mean_kappa=viscosity,research_capped_mean_heat=heat,
            research_capped_nmid=nmid,research_capped_transport=operator,research_capped_trace=moments['trace'],
            research_capped_RK_status=moments['status'].astype(vs.kappaM.dtype),
            research_capped_RK_accepted=moments['accepted'].astype(vs.kappaM.dtype),
            research_capped_RK_rejected=moments['rejected'].astype(vs.kappaM.dtype),
            research_capped_minimum_stage_energy=moments['minimum_stage_energy'])

    thermodynamics.advect_temp_salt_enthalpy=symmetric_premix
    friction.implicit_vert_friction=midpoint_friction
    thermodynamics.vertmix_tempsalt=midpoint_vertmix
    thermodynamics.diag_P_diss_v=midpoint_work
    tke.integrate_tke_kernel=midpoint_banks
    return dict(helper=reference(__file__),primitive=reference(Path(__file__).with_name('native_capped_full_moments_v2.py')),
        fixed_point_iterations=iterations,coarse_fixed_point_iterations=coarse_iterations,physical_shear=physical_shear,transport_generator=transport_generator,
        replaced=['friction.implicit_vert_friction','thermodynamics.vertmix_tempsalt','thermodynamics.diag_P_diss_v','tke.integrate_tke_kernel'],
        scope='Zero-surface-forcing capped flat64x4x4 quadratic-EOS2 research finite-bank formulation with separately recorded centered nonlinear conversion,all1024physicalenergy nodes. Native TDMA/CN,pressure,checkpointcarry and original source/background selection remain active. No full-state derivative or production/default/global support claim.',
        background_diffusivity=background_diffusivity,background_bisection_iterations=48,background_adaptive_refinement_iterations=48,
        background_refinement_trigger_eps=500,background_refinement_roundoff_eps=8,
        background_convention='Column-wide feasible diffusivity fraction pays exact centered interior PE work from each Wbank. No background-bank transport, recharge or physical-TKE production; signed surface PE input is separate. Implicit scalar constraint supplies smooth active/ample derivatives. Empty-bank and branch-boundary products require separate validation.',
        root_variable='Joint1024 absolute mean capped Wviscosities, including surface transport links; device-resident32 fixedpointiterations. Bounded implicit tangent solver is unverified until separately checked; no incoming-energy division.',
        transport_convention='The replacement energy kernel includes the native upwind spatial TKE generator on incoming Wgrid velocity, coupled to source/loss/vertical transport through exact joint moments. Native explicit-advection switches remain off because that original kernel is replaced. Adaptive capped energy/viscosity/heat moments replace the earlier uncapped exponential; this is the separately verified capped research formulation.',
        source_convention='Instantaneous production is the positive linear midpoint-shear operator applied to evolving viscosity. Its mean equals the stored friction credit at the mean-viscosity root. Stored K_diss_v is squared midpoint CN friction-stage work, credited to physical TKE exactly once. Later pressure/explicit momentum work is separate; no shear recomputation from mixed-stage halos. Mixing trial, root, TKEloss and work use the ABadvected pre-mixing tracer state. Horizontal diffusion, biharmonic mixing and tracer sources are excluded; derivative and longer-transfer claims require separate validation.')
