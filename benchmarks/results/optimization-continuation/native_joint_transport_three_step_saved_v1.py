"""Independent native joint-transport state and energy audit at two original inputs."""
from pathlib import Path
import ast,hashlib,json,time,traceback
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
B=Path(__file__).resolve().parent
SP=B/'native-joint-transport-three-step-saved-v1-specification.json';SPEC=json.loads(SP.read_text())
OUT=B/'native-joint-transport-three-step-saved-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble;L=LD
result=dict(status='running',checks=0,new_native_steps=0,AD_calls=0,cases=[],physical_pairs=0)
def ref(p):
 p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(okay,name):
 result['checks']+=1;assert bool(okay),name
def functions(item,names):
 source=checked(item);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())



def advection_derivative(a,tangent):
    velocity=projected(a);dstate=dict(a,u=tangent['u'],v=tangent['v'],w_wgrid=tangent['w_wgrid']);dvelocity=projected(dstate);u,v,w,width=velocity;du,dv,dw,_=dvelocity
    volume=(a['area_t'][2:4,2:4,None].astype(LD)*width).ravel();out=np.zeros((16,16),dtype=LD);eps=LD(np.finfo(float).eps)
    def node(i,j,k):return ((i-2)*2+j-2)*4+k
    def face(left,right,speed,dspeed,area):
        if speed==0:check(abs(dspeed)<=500*eps*max(1,abs(dspeed)),'zero-speed face has zero directional speed')
        donor,receiver=(left,right) if speed>=0 else (right,left);rate=(dspeed if speed>=0 else -dspeed)*area
        out[donor,donor]-=rate/volume[donor];out[receiver,donor]+=rate/volume[receiver]
    for i in (2,3):
        for j in (2,3):
            for k in range(4):face(node(i,j,k),node(2+(i-1)%2,j,k),u[i,j,k],du[i,j,k],LD(a['dyt'][j])*width[k])
        for k in range(4):face(node(i,2,k),node(i,3,k),v[i,2,k]*LD(a['cosu'][2]),dv[i,2,k]*LD(a['cosu'][2]),LD(a['dxt'][i])*width[k])
    for i in (2,3):
        for j in (2,3):
            for k in range(3):face(node(i,j,k),node(i,j,k+1),w[i,j,k],dw[i,j,k],LD(a['area_t'][i,j]))
    return out

def mixing_mid(b,settings,values=None):
 v=b if values is None else values;r=(slice(2,4),slice(2,4));t=int(b['tau']);dt=LD(settings['dt_mom'])
 temp=v['temp'][r][:,:,:,t].astype(LD)-dt*v['dtemp_vmix'][r].astype(LD)
 salt=v['salt'][r][:,:,:,t].astype(LD)-dt*v['dsalt_vmix'][r].astype(LD)
 n=LD(settings['grav'])*(LD(1.67e-4)*np.diff(temp,axis=-1)-LD(.78e-3)*np.diff(salt,axis=-1))/b['dzw'][:-1].astype(LD)
 return (np.concatenate((n,n[...,-1:]),axis=-1)+v['Nsqr'][r][:,:,:,t].astype(LD))/2

def observer_tangent(a, b, d, normal, settings):
    r = (slice(2, 4), slice(2, 4))
    t0, t1 = (int(a['tau']), int(b['tau']))
    dt = LD(settings['dt_mom'])
    mid = mixing_mid(b,settings)
    dm = mixing_mid(b,settings,d)
    gamma = LD(settings['c_eps']) * np.sqrt(mid / 2)
    dgamma = gamma * dm / (2 * mid)
    mean = b['tke_diss'][r].astype(LD) / gamma
    dmean = (d['tke_diss'][r].astype(LD) - mean * dgamma) / gamma
    k = b['kappaM'][r].astype(LD)
    dk = d['kappaM'][r].astype(LD)
    width = b['dzw'].astype(LD).copy()
    width[-1] /= 2
    imported = np.zeros_like(mean)
    for i in range(3):
        flux = LD(settings['alpha_tke']) / (2 * LD(b['dzt'][i + 1])) * ((dk[..., i] + dk[..., i + 1]) * (mean[..., i + 1] - mean[..., i]) + (k[..., i] + k[..., i + 1]) * (dmean[..., i + 1] - dmean[..., i]))
        imported[..., i] += flux / width[i]
        imported[..., i + 1] -= flux / width[i + 1]
    operator=advection_matrices(a,projected(a))[0];operator_tangent=advection_derivative(a,d)
    imported+=(operator@dmean.ravel()+operator_tangent@mean.ravel()).reshape(2,2,4)
    e = normal['energy'].astype(LD)
    coef = normal['coefficient'].astype(LD)
    bank = LD(normal['background'])
    boundary = normal['boundary'].astype(LD)
    sl = (*r, slice(None), t1)
    feature = np.concatenate((d['temp'][sl].astype(LD).ravel(), d['salt'][sl].astype(LD).ravel(), (d['tke'][sl].astype(LD) / LD('1e-6')).ravel(), (d['kappaH'][r][..., :3].astype(LD) / coef[..., :3]).ravel(), d['u'][sl].astype(LD).ravel(), d['v'][sl].astype(LD).ravel(), (dt * d['K_diss_v'][r].astype(LD) / e).ravel(), (dt * d['P_diss_v'][r].astype(LD) / e).ravel(), (dt * d['tke_diss'][r].astype(LD) / e).ravel(), (dt * imported / e).ravel(), (d['research_background_energy'][r].astype(LD) / bank).ravel(), (d['research_background_kappa'][r][..., :3].astype(LD) / LD('2e-5')).ravel(), (dt * d['research_background_work'][r].astype(LD) / bank).ravel(), d['research_background_factor'][r].astype(LD).ravel(), (d['research_boundary_pe_flux'][r].astype(LD) / boundary).ravel()))
    rho = LD(settings['rho_0'])
    wv = a['area_t'][r][..., None].astype(LD) * width
    volume = a['area_t'][r][..., None].astype(LD) * a['dzt'].astype(LD)
    pe = rho * LD(settings['grav']) * np.sum((-LD(0.000167) * d['temp'][sl].astype(LD) + LD(0.00078) * d['salt'][sl].astype(LD)) * volume * a['zt'].astype(LD))
    physical = rho * dt * np.sum((dk[..., :3] * mid[..., :3] + k[..., :3] * dm[..., :3]) * wv[..., :3])
    allocation = np.array([pe, rho * dt * np.sum(d['K_diss_v'][r].astype(LD) * wv), rho * dt * np.sum(d['tke_diss'][r].astype(LD) * wv), rho * np.sum(d['tke'][sl].astype(LD) * wv), rho * dt * np.sum(imported[..., 1] * wv[..., 1]), physical, rho * dt * np.sum(d['research_background_work'][r].astype(LD) * wv), rho * np.sum(d['research_background_energy'][r].astype(LD) * wv)], dtype=LD)
    return (feature, allocation)

def physical_work(a, b, settings):
    t0, t1 = (int(a['tau']), int(b['tau']))
    mid = mixing_mid(b,settings)[...,:3]
    return LD(settings['rho_0']) * LD(settings['dt_mom']) * np.sum(b['kappaM'][2:4, 2:4, :3].astype(LD) * mid * a['area_t'][2:4, 2:4, None].astype(LD) * a['dzw'][:3].astype(LD))

def features(a, b, normalization, settings):
    t0, t1 = (int(a['tau']), int(b['tau']))
    r = (slice(2, 4), slice(2, 4))
    sl = (*r, slice(None), t1)
    energy, coefficient = (normalization['energy'].astype(LD), normalization['coefficient'].astype(LD))
    bank_ref = LD(normalization['background'])
    boundary = normalization['boundary'].astype(LD)
    nmid = mixing_mid(b,settings)
    gamma = LD(settings['c_eps']) * np.sqrt(nmid / 2)
    mean = b['tke_diss'][r].astype(LD) / gamma
    k = b['kappaM'][r].astype(LD)
    h = b['dzt'].astype(LD)
    width = b['dzw'].astype(LD).copy()
    width[-1] /= 2
    imported = np.zeros_like(mean)
    for i in range(3):
        flux = LD(settings['alpha_tke']) * 0.5 * (k[..., i] + k[..., i + 1]) * (mean[..., i + 1] - mean[..., i]) / h[i + 1]
        imported[..., i] += flux / width[i]
        imported[..., i + 1] -= flux / width[i + 1]
    imported+=(advection_matrices(a,projected(a))[0]@mean.ravel()).reshape(2,2,4)
    dt = LD(settings['dt_tracer'])
    return np.concatenate((b['temp'][sl].astype(LD).ravel(), (b['salt'][sl].astype(LD) - 35).ravel(), (b['tke'][sl].astype(LD) / LD('1e-6')).ravel(), (b['kappaH'][r][..., :-1].astype(LD) / coefficient[..., :-1]).ravel(), b['u'][sl].astype(LD).ravel(), b['v'][sl].astype(LD).ravel(), (dt * b['K_diss_v'][r].astype(LD) / energy).ravel(), (dt * b['P_diss_v'][r].astype(LD) / energy).ravel(), (dt * b['tke_diss'][r].astype(LD) / energy).ravel(), (dt * imported / energy).ravel(), (b['research_background_energy'][r].astype(LD) / bank_ref).ravel(), (b['research_background_kappa'][r][..., :-1].astype(LD) / LD('2e-5')).ravel(), (dt * b['research_background_work'][r].astype(LD) / bank_ref).ravel(), b['research_background_factor'][r].astype(LD).ravel(), (b['research_boundary_pe_flux'][r].astype(LD) / boundary).ravel()))

def background_selection(a,b,s,reference_values,crit):
    r=(slice(2,4),slice(2,4));factor=b['research_background_factor'][r];extra=b['research_background_kappa'][r];eps=LD(np.finfo(float).eps);dt=LD(s['dt_mom']);g=LD(s['grav']);width=a['dzw'];kappa=b['kappaM'][r]
    check(np.all((factor>=0)&(factor<=1)),'funded factor in original feasible interval')
    check(np.allclose(extra[...,:3],2e-5*factor[...,None],rtol=500*eps,atol=0) and np.all(extra[...,-1]==0),'one common funded extra coefficient per column')
    values=[]
    for i in range(2):
        for j in range(2):
            pre_t=reference_values['pre']['temp'][i,j];pre_s=reference_values['pre']['salt'][i,j];available=a['research_background_energy'][i+2,j+2,:3].astype(LD);old_factor=float(factor[i,j])
            def debit(f):
                added=np.r_[np.full(3,2e-5*f),0.];total=kappa[i,j]+added
                temp=cn(pre_t,total,a['dzt'],width,float(dt),a['forc_temp_surface'][i+2,j+2]);saltref=pre_s[:1];salt=cn(pre_s-saltref,total,a['dzt'],width,float(dt),a['forc_salt_surface'][i+2,j+2])+saltref
                npre=g*(LD(1.67e-4)*np.diff(pre_t.astype(LD))-LD(.78e-3)*np.diff(pre_s.astype(LD)))/width[:3].astype(LD);npost=g*(LD(1.67e-4)*np.diff(temp.astype(LD))-LD(.78e-3)*np.diff(salt.astype(LD)))/width[:3].astype(LD)
                return dt*added[:3].astype(LD)*(npre+npost)/2
            full=debit(1.);actual=debit(old_factor);scale=max(float(available.max()),1e-300)
            check(np.max(actual-available)<=500*eps*scale,'independent actual debit feasible at original500eps')
            if old_factor==1.:
                check(np.all(b['research_background_energy'][i+2,j+2,:3]>0) and np.max(full-available)<=500*eps*scale,'ample branch independently feasible')
                values.append(dict(i=i+2,j=j+2,factor=old_factor,active_interface=None))
            else:
                check(np.max(full-available)>0,'unfunded full mixing is independently infeasible')
                root=brentq(lambda f:float(np.max(debit(f)-available)/scale),0.,1.,xtol=1e-15,rtol=4*np.finfo(float).eps)
                check(np.isclose(root,old_factor,rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'independent scalar feasible-limit root')
                slack=b['research_background_energy'][i+2,j+2,:3].astype(LD);active=np.flatnonzero(slack<=500*eps*available)
                check(len(active)==1 and np.all(slack>=0),'one unique original bank exhausts within500epswithout clipping')
                check(abs(actual[active[0]]-available[active[0]])<=500*eps*scale,'limiting debit complementarity at original precision')
                values.append(dict(i=i+2,j=j+2,factor=old_factor,independent_factor=float(root),active_interface=int(active[0]),retained_limiting_energy=float(slack[active[0]]),full_mixing_overdraw=float(np.max(full-available))))
    return values

def audit_physical_pair(entry,raw,primary,original,reference):
    a,b=read(entry['initial']),read(entry['endpoint']);s=raw['settings'];crit=primary['physical_criteria'];eps=LD(np.finfo(float).eps)
    check(len(a)==150 and a.keys()==b.keys() and all(np.isfinite(v).all() and v.shape==a[n].shape and v.dtype==a[n].dtype for n,v in b.items()),'complete finite150carry')
    r=(slice(2,4),slice(2,4));t0,t1,tm=int(a['tau']),int(b['tau']),int(a['taum1']);dt=LD(s['dt_mom']);rho=LD(s['rho_0']);g=LD(s['grav']);bt=LD(1.67e-4);bs=LD(.78e-3);constants=dict(theta0=9.85,S0=35.)
    h=a['dzt'].astype(LD);d=a['dzw'].astype(LD);width=d.copy();width[-1]/=2;wv=a['area_t'][r][...,None].astype(LD)*width;volume=a['area_t'][r][...,None].astype(LD)*h
    check(t1==int(a['taup1']) and int(b['taum1'])==t0 and int(b['carry_failure_code'])==0 and int(b['itt'])==int(a['itt'])+1 and float(b['time']-a['time'])==dt,'time/status/history rotation')
    for n in ('temp','salt','u','v','tke','Nsqr'):check(np.array_equal(a[n][...,t0],b[n][...,t0]),'incoming history retained')
    check(np.all(a['v']==0) and not s['enable_partial_cells'] and not s['coord_degree'] and np.all(a['cost']==1) and np.all(a['cosu']==1),'reference flat zonal scope')
    adv,center,vol=advection_matrices(a,projected(a));native=read(entry['transport_generator'])['generator'].astype(LD)
    check(np.max(abs(native-adv))<=500*eps*np.max(abs(adv)),'independent donor-face versus native basis operator')
    check(np.all(native-np.diag(np.diag(native))>=0) and np.all(np.diag(native)<=0),'positive transport generator')
    check(np.max(abs(vol@native))<=500*eps*np.max(vol@abs(native)),'weighted conservative joint operator')
    k=b['kappaM'][r];reference_values=evaluate(a,b,s,k,np.asarray(adv,float))
    friction={n:a[n][...,t0].astype(LD)+dt*b['d'+n+'_mix'].astype(LD) for n in ('u','v')}
    predicted={n:a[n][...,t0].astype(LD)+dt*((LD('1.5')+LD(s['AB_eps']))*b['d'+n][...,t0].astype(LD)-(LD('.5')+LD(s['AB_eps']))*a['d'+n][...,tm].astype(LD))*a['maskT'] for n in ('temp','salt')};predict_errors={}
    for n in ('temp','salt'):
        check(np.allclose(reference_values[n],b[n][r][:,:,:,t1],rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'independent dense CNtracer equation')
        pre=b[n][r][:,:,:,t1].astype(LD)-dt*b['d'+n+'_vmix'][r].astype(LD);predict_errors[n]=float(np.max(abs(pre-predicted[n][r])))
        check(np.allclose(pre,predicted[n][r],rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'actual ABhistory predictor matches trial')
    check(np.allclose(friction['u'][r],reference_values['u'],rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']) and np.all(friction['v'][r]==0),'independent CNfriction equations')
    check(np.allclose(b['K_diss_v'][r],reference_values['production'],rtol=1e-12,atol=1e-18),'independent squared-midpoint friction source')
    # Actual mean recovered from the native dissipated-heat diagnostic.
    n=reference_values['nmid'].astype(LD);gamma=reference_values['gamma'].astype(LD);mean=b['tke_diss'][r].astype(LD)/gamma;end=b['tke'][r][:,:,:,t1].astype(LD);oldenergy=a['tke'][r][:,:,:,t0].astype(LD)
    check(np.allclose(end,reference_values['end'],rtol=1e-11,atol=1e-16) and np.allclose(mean,reference_values['mean'],rtol=1e-11,atol=1e-16),'independent joint exponential endpoint and mean')
    def rhs(t,y):return np.r_[reference_values['matrix']@y[:16]+reference_values['production'].ravel(),y[:16]]
    ode=solve_ivp(rhs,(0,float(dt)),np.r_[reference_values['old'],np.zeros(16)],method='DOP853',rtol=1e-13,atol=1e-17)
    check(ode.success and np.allclose(end.ravel(),ode.y[:16,-1],rtol=1e-11,atol=1e-16) and np.allclose(mean.ravel(),ode.y[16:,-1]/dt,rtol=1e-11,atol=1e-16),'independent ODE actual endpoint and mean')
    root=float(np.max(abs(k-reference_values['rate']*mean)/np.maximum(k,reference_values['rate']*mean)));check(root<=crit['root_absolute'],'original constitutive root')
    check(np.all(end>=0) and np.all(mean>=0) and np.all(b['research_background_energy']>=0) and np.all(n>0),'strict positive stable energy banks')
    check(np.all(k>=0) and np.max(k)<s['kappaM_max'] and np.allclose(b['kappaH'][r],k+b['research_background_kappa'][r],rtol=1e-12,atol=0),'separate uncapped physical and funded mixing')
    work=dt*k.astype(LD)*n;work[...,-1]=0;bgwork=dt*b['research_background_kappa'][r].astype(LD)*n;bgwork[...,-1]=0;heat=dt*b['tke_diss'][r].astype(LD)
    check(np.allclose(dt*b['P_diss_v'][r],work+bgwork,rtol=500*eps,atol=0) and np.allclose(dt*b['research_background_work'][r],bgwork,rtol=500*eps,atol=0),'actual midpoint work debits exactly once')
    flow=(dt*reference_values['transport'].astype(LD)@mean.ravel()).reshape(2,2,4);bank=oldenergy+dt*b['K_diss_v'][r].astype(LD)+flow-end-work-heat;scale=np.max(oldenergy+dt*b['K_diss_v'][r].astype(LD)+np.maximum(flow,0));bankerror=float(np.max(abs(bank))/scale)
    check(bankerror<=crit['bank_relative_eps']*eps,'original per-interface physical energy identity with joint transport')
    b0=a['research_background_energy'][r].astype(LD);b1=b['research_background_energy'][r].astype(LD)
    check(np.all(abs(b1-b0+bgwork)<=500*eps*np.maximum(b0,bgwork)),'original finite background debit')
    selection=background_selection(a,b,s,reference_values,crit)
    check(np.array_equal(b['research_background_energy'][-2:],b['research_background_energy'][2:4]) and np.array_equal(b['research_background_energy'][:2],b['research_background_energy'][-4:-2]),'exact periodic bank carry')
    cap=np.minimum(-a['zw'].astype(LD)+d/2,a['ht'][r][...,None].astype(LD)+a['zw'].astype(LD));fraction=float(max(np.max(np.sqrt(2*oldenergy/a['Nsqr'][r][:,:,:,t0])/cap),np.max(np.sqrt(2*mean/n)/cap)))
    check(fraction<crit['maximum_internal_cap_fraction'],'original inactive mixing-length caps')
    temp=b['temp'][r][:,:,:,t1].astype(LD);salt=b['salt'][r][:,:,:,t1].astype(LD);density=rho*(-bt*(temp-LD(9.85))+bs*(salt-35));ns=g*(bt*np.diff(temp,axis=-1)-bs*np.diff(salt,axis=-1))/d[:-1];ns=np.concatenate((ns,ns[...,-1:]),axis=-1)
    check(np.allclose(b['rho'][r][:,:,:,t1],density,rtol=1e-12,atol=1e-13) and np.allclose(b['Nsqr'][r][:,:,:,t1],ns,rtol=1e-11,atol=1e-14),'independent linear EOS and stratification')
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
        area=a['area_'+n][r][...,None].astype(LD);face_volume=area*h*mask;old=a[n][r][:,:,:,t0].astype(LD)
        extra_ke+=rho/2*np.sum((actual-friction[n][r])*(actual+friction[n][r])*face_volume)
        friction_ke+=rho/2*np.sum((friction[n][r]-old)*(friction[n][r]+old)*face_volume)
    mixpe=rho*g*np.sum((-bt*(temp-predicted['temp'][r])+bs*(salt-predicted['salt'][r]))*volume*a['zt'].astype(LD));advpe=rho*g*np.sum((-bt*(predicted['temp'][r]-a['temp'][r][:,:,:,t0])+bs*(predicted['salt'][r]-a['salt'][r][:,:,:,t0]))*volume*a['zt'].astype(LD))
    boundary=-rho*g*bt*LD(a['zt'][-1])*dt*np.sum(a['forc_temp_surface'][r].astype(LD)*a['area_t'][r].astype(LD))
    check(abs(mixpe-boundary-rho*np.sum((work+bgwork)*wv))<=LD(crit['PE_recovery_bound_J']),'original actual mixing PEwork recovery')
    sourcej=rho*dt*np.sum(reference_values['production'].astype(LD)*wv);global_bound=LD(0)
    for i in range(2):
        for j in range(2):
            volcell=volume[i,j];z=a['zt'].astype(LD);ke0=ke1=LD(0)
            for name in ('u','v'):
                face=a['area_'+name][i+2,j+2].astype(LD)*h*a['maskU' if name=='u' else 'maskV'][i+2,j+2]
                ke0+=rho/2*np.sum(a[name][i+2,j+2,:,t0].astype(LD)**2*face);ke1+=rho/2*np.sum(b[name][i+2,j+2,:,t1].astype(LD)**2*face)
            pe0=rho*g*np.sum((-bt*(a['temp'][i+2,j+2,:,t0].astype(LD)-LD(9.85))+bs*(a['salt'][i+2,j+2,:,t0].astype(LD)-35))*volcell*z);pe1=rho*g*np.sum((-bt*(temp[i,j]-LD(9.85))+bs*(salt[i,j]-35))*volcell*z)
            terms=[ke0,ke1,pe0,pe1,rho*np.sum(oldenergy[i,j]*wv[i,j]),rho*np.sum(end[i,j]*wv[i,j]),rho*dt*np.sum(reference_values['production'][i,j]*wv[i,j]),rho*np.sum(work[i,j]*wv[i,j]),rho*np.sum(heat[i,j]*wv[i,j]),rho*np.sum(b0[i,j]*wv[i,j]),rho*np.sum(b1[i,j]*wv[i,j]),rho*np.sum(bgwork[i,j]*wv[i,j]),-rho*g*bt*z[-1]*dt*LD(a['forc_temp_surface'][i+2,j+2])*LD(a['area_t'][i+2,j+2])]
            global_bound+=500*eps*(sum(abs(q) for q in terms)+1)
    global_bound+=500*eps*(abs(extra_ke)+abs(advpe));reduced_energy=friction_ke+mixpe-boundary+rho*np.sum((end-oldenergy+b1-b0+heat)*wv)
    check(abs(reduced_energy)<=global_bound and abs(friction_ke+sourcej)<=global_bound,'original global mixing/TKE/background/heat and CNkinetic-source budgets')
    # Original native tracer-advection, continuity, free-surface and inventory oracle.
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
    check(abs(reduced_energy+surface_pe)<=global_bound,'original global budget including surface energy')
    return dict(label=entry['label'],maximum_root_residual=root,maximum_physical_bank_relative_error=bankerror,maximum_internal_cap_fraction=fraction,global_energy_residual_J=float(reduced_energy+surface_pe),original_global_recovery_bound_J=float(global_bound),mixing_work_J=float(rho*np.sum(work*wv)),maximum_native_reference_endpoint_error=float(np.max(abs(end-reference_values['end']))),maximum_operator_error=float(np.max(abs(native-adv))),background_selection=selection)

def run():
 checked(SPEC['producer']);raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer'])
 check(raw['status']=='measured' and raw['native_evaluations']==16 and raw['AD_calls']==4 and len(raw['FD'])==4,'completed frozen three-step batch')
 check(all(c['passed'] for c in raw['checks']),'native prerequisites')
 check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean native resource record')
 check(json.loads(checked(primary['successive_verification']).read_text())['successive_joint_transport_admitted'],'successive physical prerequisite')
 for name in ('policy','primitive','simulation_helper','carry_helper','observer_helper'):checked(primary[name])
 normal=read(raw['normalization']);settings=raw['settings'];rho=LD(settings['rho_0']);g=LD(settings['grav']);dt=LD(settings['dt_mom']);eps=LD(np.finfo(float).eps);r=(slice(2,4),slice(2,4))
 initial=read(raw['initial']);unperturbed=read(primary['unperturbed_initial']);floating={n for n,v in initial.items() if np.issubdtype(v.dtype,np.floating)}
 mode={n:initial[n].astype(LD)-unperturbed[n].astype(LD) for n in ('u','w')}
 width=initial['dzw'].astype(LD).copy();width[-1]/=2;wv=initial['area_t'][r][...,None].astype(LD)*width;volume=initial['area_t'][r][...,None].astype(LD)*initial['dzt'].astype(LD)
 initial_energy=rho*np.sum(initial['tke'][r][:,:,:,int(initial['tau'])].astype(LD)*wv)
 def control(a,z):
  check(a.keys()==initial.keys() and all(np.array_equal(a[n],initial[n]) for n in a if n not in ('u','w')),'only initial circulation varies')
  for n in mode:check(np.allclose(a[n],initial[n].astype(LD)+(LD(str(z[0]))-1)*mode[n],rtol=0,atol=500*eps*max(1,np.max(abs(initial[n])))),'analytic complete circulation histories')
 def pe_tangent(d,t):
  return rho*g*np.sum((-LD(1.67e-4)*d['temp'][r][:,:,:,t].astype(LD)+LD(.78e-3)*d['salt'][r][:,:,:,t].astype(LD))*volume*initial['zt'].astype(LD))
 functions(SPEC['reference_helper'],{'cn','evaluate'});functions(SPEC['transport_helper'],{'projected','advection_matrices'})
 physical=[]
 def audit_pair(pair,step):
  a,b=read(pair['initial']),read(pair['endpoint']);q=audit_physical_pair(pair,raw,primary,None,None);result['physical_pairs']+=1
  selection=q['background_selection'];check(all(v['active_interface'] is None for v in selection) if step<2 else all(v['active_interface']==2 for v in selection),'original ample-to-unique-limited branch at every actual point')
  t0,t1=int(a['tau']),int(b['tau']);f=features(a,b,normal,settings);imported=f[140:156].reshape(2,2,4)*normal['energy'].astype(LD)
  pe=rho*g*np.sum((-LD(1.67e-4)*(b['temp'][r][:,:,:,t1].astype(LD)-a['temp'][r][:,:,:,t0].astype(LD))+LD(.78e-3)*(b['salt'][r][:,:,:,t1].astype(LD)-a['salt'][r][:,:,:,t0].astype(LD)))*volume*initial['zt'].astype(LD))
  alloc=np.array([pe,rho*dt*np.sum(b['K_diss_v'][r].astype(LD)*wv),rho*dt*np.sum(b['tke_diss'][r].astype(LD)*wv),rho*np.sum(b['tke'][r][:,:,:,t1].astype(LD)*wv),rho*np.sum(imported[...,1]*wv[...,1]),physical_work(a,b,settings),rho*dt*np.sum(b['research_background_work'][r].astype(LD)*wv),rho*np.sum(b['research_background_energy'][r].astype(LD)*wv)],dtype=LD)
  physical.append(dict(q,step=step+1));return f,alloc
 def cumulative(alloc):
  value=np.sum(alloc,axis=0);value[3]=alloc[-1][3];value[7]=alloc[-1][7];return value
 def trajectory(row,label):
  control(read(row['initial']),row['controls']);previous=row['initial'];observations=[];allocations=[]
  check(len(row['states'])==len(row['step_features'])==3,'three actual steps')
  for step,state in enumerate(row['states']):
   f,alloc=audit_pair(dict(initial=previous,endpoint=state,label=label,transport_generator=row['operators'][step]),step)
   check(np.allclose(f,read(row['step_features'][step])['features'],rtol=1e-12,atol=1e-11),'independent208actual observations')
   recorded=row['step_work_J'][step];check(abs(alloc[5]-recorded)<=500*eps*abs(alloc[5]),'independent physical mixing work')
   observations.append(f);allocations.append(alloc);previous=state
  return observations,allocations,cumulative(allocations)
 nominal=dict(raw['baseline'],controls=[1.],step_work_J=raw['baseline']['step_work']);base_features,base_allocations,base_cumulative=trajectory(nominal,'baseline')
 # Verify the declared physical equivalence against every historical point, without claiming ghost equality.
 for actual_item,old_item in zip(raw['baseline']['states'],primary['historical_states'],strict=True):
  actual,old=read(actual_item),read(old_item);check(actual.keys()==old.keys() and all(np.array_equal(v[2:4,2:4],old[n][2:4,2:4]) if v.ndim>=2 and v.shape[:2]==(6,6) else np.array_equal(v,old[n]) for n,v in actual.items()),'historical physical interiors bitwise preserved')
 product=raw['products'][0];initial_d=read(product['initial_tangent']);check(initial_d.keys()==floating and all(np.array_equal(v,mode[n] if n in mode else np.zeros_like(v)) for n,v in initial_d.items()),'analytic complete initial circulation tangent')
 tangents=[];allocations=[];errors=[];previous=initial
 for step,item in enumerate(product['steps']):
  b=read(raw['baseline']['states'][step]);d=read(item['carry_tangent']);check(d.keys()==floating and all(np.isfinite(v).all() and v.shape==initial[n].shape for n,v in d.items()),'complete finite carried tangent')
  f,alloc=observer_tangent(previous,b,d,normal,settings);alloc[0]-=pe_tangent(d,int(previous['tau']));native=read(item['features'])
  check(np.allclose(f,native['tangent'],rtol=1e-11,atol=1e-9) and np.allclose(native['primal'],base_features[step],rtol=1e-12,atol=1e-11),'independent analytic208observation tangent')
  check(np.isclose(alloc[5],item['work_tangent'],rtol=1e-11,atol=1e-9),'independent physical mixing-work tangent')
  t0,t1=int(previous['tau']),int(b['tau']);di=rho*np.sum(d['tke'][r][:,:,:,t0].astype(LD)*wv);closure=di+alloc[1]-alloc[2]-alloc[3]-alloc[5]
  scale=rho*np.sum((abs(d['tke'][r][:,:,:,t0].astype(LD))+abs(d['tke'][r][:,:,:,t1].astype(LD))+dt*(abs(d['K_diss_v'][r].astype(LD))+abs(d['tke_diss'][r].astype(LD))+abs(d['P_diss_v'][r].astype(LD))))*wv)
  check(abs(closure)<=500*eps*(scale+1),'directional physical energy closure')
  tangents.append(f);allocations.append(alloc);errors.append(float(np.max(abs(f-native['tangent']))));previous=b
 total_derivative=cumulative(allocations);check(np.isclose(total_derivative[5],product['cumulative_work_tangent_J'],rtol=1e-11,atol=1e-9),'independent cumulative mixing-work derivative')
 reverse=raw['reverse'];carry=read(reverse['carry_gradient']);seeded=read(reverse['products']);seed=np.cos(np.arange(208)+.5);seed/=np.linalg.norm(seed)
 check(carry.keys()==floating and all(np.isfinite(v).all() and v.shape==initial[n].shape for n,v in carry.items()),'complete finite initial cotangent')
 check(np.array_equal(seed,seeded['seed']),'frozen terminal observation seed');gradient=sum(np.sum(carry[n].astype(LD)*mode[n]) for n in mode);target=np.dot(tangents[-1],seed.astype(LD));transpose=abs(gradient-target)
 check(np.allclose([gradient],seeded['gradient'],rtol=primary['criteria']['transpose_rtol'],atol=primary['criteria']['transpose_atol']) and np.isclose(gradient,target,rtol=primary['criteria']['transpose_rtol'],atol=primary['criteria']['transpose_atol']),'independent three-step complete reverse contraction')
 replay,last=read(reverse['endpoint']),read(raw['baseline']['states'][-1]);check(replay.keys()==last.keys() and all(np.array_equal(replay[n],last[n]) for n in last),'exact150field checkpoint final replay')
 stats=reverse['statistics'];check(stats['forward_steps']==3 and stats['reverse_steps']==3 and stats['recomputed_steps']==4 and stats['peak_ram_checkpoints']==2 and stats['reverse_compiler_options']==primary['reverse']['compiler_options'],'frozen three-step checkpoint schedule')
 cases={};trials=[];entries=[];cumulative_entries=[]
 for row in raw['FD']:
  fs,alloc,total=trajectory(row,'FD-'+str(row['epsilon'])+'-'+str(row['sign']));cases[(row['epsilon'],row['sign'])]=(fs,alloc,total)
  change=total[5]-base_cumulative[5];pred=LD(row['sign'])*LD(str(row['epsilon']))*total_derivative[5]
  trials.append(dict(epsilon=row['epsilon'],sign=row['sign'],cumulative_physical_work_change_J=float(change),predicted_change_J=float(pred),remainder_J=float(abs(change-pred)),prediction_error_fraction=float(abs(change-pred)/abs(pred))))
 for epsilon in primary['FD_scales']:
  plus,minus=cases[(epsilon,1)],cases[(epsilon,-1)]
  for step in range(3):
   fd=(plus[0][step]-minus[0][step])/(2*LD(str(epsilon)));afd=(plus[1][step]-minus[1][step])/(2*LD(str(epsilon))*initial_energy)
   error=[float(np.linalg.norm(fd[lo:hi]-tangents[step][lo:hi])) for _,lo,hi in primary['feature_groups']];bound=[primary['criteria']['FD_absolute']+primary['criteria']['FD_relative']*float(np.linalg.norm(tangents[step][lo:hi])) for _,lo,hi in primary['feature_groups']]
   passed=[e<=v for e,v in zip(error,bound)];ae=abs(afd-allocations[step]/initial_energy);ab=primary['criteria']['FD_absolute']+primary['criteria']['FD_relative']*abs(allocations[step]/initial_energy)
   check(all(passed) and np.all(ae<=ab),'original stepwise groupedFD/allocation criteria')
   entries.append(dict(epsilon=epsilon,step=step+1,feature_group_pass=passed,feature_error_to_tolerance=[e/v for e,v in zip(error,bound)],allocation_pass=(ae<=ab).tolist()))
  fd=(plus[2]-minus[2])/(2*LD(str(epsilon))*initial_energy);error=abs(fd-total_derivative/initial_energy);bound=primary['criteria']['FD_absolute']+primary['criteria']['FD_relative']*abs(total_derivative/initial_energy)
  check(np.all(error<=bound),'original cumulative allocation FDcriteria');cumulative_entries.append(dict(epsilon=epsilon,passes=(error<=bound).tolist()))
 orders=[]
 for sign in (-1,1):
  pair=[next(t for t in trials if t['sign']==sign and t['epsilon']==e) for e in (.001,.0003)];order=float(np.log(LD(pair[1]['remainder_J'])/LD(pair[0]['remainder_J']))/np.log(LD('.0003')/LD('.001')))
  orders.append(dict(sign=sign,order=order,passed=order>=primary['finite_criteria']['minimum_Taylor_order']))
 admitted=all(t['passed'] for t in orders) and all(t['prediction_error_fraction']<=primary['finite_criteria']['maximum_prediction_error_fraction'] for t in trials if t['sign']==1 and t['epsilon']==.001)
 check(result['physical_pairs']==15,'all15ordinary physical pairs')
 result.update(status='verified',three_step_circulation_admitted=admitted,physical=physical,feature_group_checks=90,step_allocation_checks=48,cumulative_allocation_checks=16,FD=entries,cumulative_FD=cumulative_entries,Taylor_orders=orders,Taylor_trials=trials,cumulative_physical_work_derivative_J=float(total_derivative[5]),maximum_transpose_error=float(transpose),maximum_analytic_observer_error=max(errors),checkpoint_final150fields_exact=True,decision='Three-step circulation response through limiting background funds passes original physical/derivative/finite gates.' if admitted else 'Physical and derivative evidence retained; original cumulative finite-response gate remains failed.',scope='Coherent V13three fine steps through2.63671875s, normalized circulation strength. Actual native free-surface and unique limiting third-step Wbank. Final150field replay verified; no longer-time, matched-time, funding-control, source-model, nonlinear or global adoption.',original_native_funding_Taylor_gate_cleared=False)

try:
 run()
except Exception:
 result.update(status='failed',error=traceback.format_exc())
finally:
 result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START);OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','three_step_circulation_admitted','physical_pairs','feature_group_checks','maximum_transpose_error','Taylor_orders','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
