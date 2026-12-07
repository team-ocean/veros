"""Independent 80-digit preparation and continuous-event variational equations."""
import numpy as np
import mpmath as mp


def exact(x):
    return x if isinstance(x,mp.mpf) else mp.mpf(float(x))


def cn_tangent(old,endpoint,k,dk,h,d,dt):
    n=len(h);A=mp.matrix(n,n);dA=mp.matrix(n,n)
    for j in range(n-1):
        for matrix,q in ((A,k[j]/d[j]),(dA,dk[j]/d[j])):
            matrix[j,j]-=q/h[j];matrix[j,j+1]+=q/h[j];matrix[j+1,j]+=q/h[j+1];matrix[j+1,j+1]-=q/h[j+1]
    return mp.lu_solve(mp.eye(n)-dt/2*A,dt/2*dA*(mp.matrix(old)+mp.matrix(endpoint)))


def prepare_reference(host,direction,endpoints,eos):
    mp.mp.dps=80;n=len(host['mu']);get=lambda key:[exact(x) for x in host[key]]
    mu,kh,h,d,width,bg,energy,previous,eke=(get(k) for k in ('mu','kh','h','d','width','bg','energy','previous','eke_rate'))
    old=[[exact(a)+exact(b) for a,b in zip(host['high'][i],host['low'][i])] for i in range(4)]
    end=[[mp.mpf(str(x)) for x in endpoints[key]] for key in ('T','S','U','V')]
    seed=list(map(exact,direction));dmu=[mu[j]*seed[j] for j in range(n)];dkh=[kh[j]*seed[n+j] for j in range(n-1)]+[mp.mpf(0)]
    tangent=[cn_tangent(old[i],end[i],kh if i<2 else mu,dkh if i<2 else dmu,h,d,exact(host['dt_tracer'] if i<2 else host['dt_mom'])) for i in range(4)]
    gravity,rho0=exact(host['gravity']),exact(host['rho0']);pressure=get('pressure');density_calls=0;derivative_queries=0
    def density(S,T,P):
        nonlocal density_calls
        density_calls+=1
        return eos['gsw_rho'](S,T,P)
    def stratification(T,S,dT=None,dS=None):
        nonlocal derivative_queries
        values=[];derivatives=[]
        for j in range(n-1):
            P=pressure[j];values.append(-gravity/rho0*(density(S[j+1],T[j+1],P)-density(S[j],T[j],P))/d[j])
            if dT is not None:
                lower=mp.diff(lambda alpha:density(S[j+1]+alpha*dS[j+1],T[j+1]+alpha*dT[j+1],P),0)
                upper=mp.diff(lambda alpha:density(S[j]+alpha*dS[j],T[j]+alpha*dT[j],P),0)
                derivative_queries+=2;derivatives.append(-gravity/rho0*(lower-upper)/d[j])
        values.append(values[-1])
        if derivatives:derivatives.append(derivatives[-1])
        return values,derivatives
    Nold,_=stratification(old[0],old[1]);Nnew,dNnew=stratification(end[0],end[1],tangent[0],tangent[1]);N=[(x+y)/2 for x,y in zip(Nold,Nnew)];dN=[x/2 for x in dNnew]
    M=[];dM=[]
    for j in range(n-1):
        U=(old[2][j+1]+end[2][j+1]-old[2][j]-end[2][j])/2;V=(old[3][j+1]+end[3][j+1]-old[3][j]-end[3][j])/2
        dU=(tangent[2][j+1]-tangent[2][j])/2;dV=(tangent[3][j+1]-tangent[3][j])/2
        M.append((U**2+V**2)/d[j]**2);dM.append(2*(U*dU+V*dV)/d[j]**2)
    M.append(mp.mpf(0));dM.append(mp.mpf(0));Q=mp.matrix(n,n);dQ=mp.matrix(n,n)
    for j in range(n-1):
        for matrix,c in ((Q,exact(host['alpha_tke'])*(mu[j]+mu[j+1])/2/h[j+1]),(dQ,exact(host['alpha_tke'])*(dmu[j]+dmu[j+1])/2/h[j+1])):
            matrix[j,j]-=c/width[j];matrix[j,j+1]+=c/width[j];matrix[j+1,j]+=c/width[j+1];matrix[j+1,j+1]-=c/width[j+1]
    ratio=exact(host['dt_tracer'])/exact(host['dt_mom']);floor=exact(host['mu_floor']);source=[M[j]*floor+eke[j] for j in range(n)];dsource=[dM[j]*floor for j in range(n)];fractions=[source[j]/(ratio*bg[j]*N[j]) for j in range(n-1)];order=sorted(range(n-1),key=lambda j:fractions[j]);limiter=order[0];limited=fractions[limiter]<1
    if limited:
        assert fractions[order[1]]>fractions[limiter]
        fraction=fractions[limiter]*(1-8*exact(np.finfo(float).eps));dfraction=fraction*(dsource[limiter]/source[limiter]-dN[limiter]/N[limiter])
    else:fraction=mp.mpf(1);dfraction=mp.mpf(0)
    base=dict(n=n,N=N,M=M,Q=Q,bg=bg,fraction=fraction,ratio=ratio,energy=energy,previous=previous,eke_rate=eke,total=exact(host['dt_mom']),ck=exact(host['ck']),ce=exact(host['ce']),mu_floor=floor)
    variation=dict(N=dN,M=dM,Q=dQ,fraction=dfraction,cn=tangent,Nnew=dNnew,source0=dsource)
    diagnostics=dict(MP_CN_tangent_solves=4,MP_density_evaluations=density_calls,MP_density_directional_queries=derivative_queries,background_limiter=limiter,background_limiter_relative_gap=float((fractions[order[1]]-fractions[limiter])/fractions[limiter]),background_limited=limited)
    return base,variation,diagnostics


def event_reference(base,variation,primal):
    n=base['n'];N=base['N'];M=base['M'];previous=base['previous'];bg=base['bg'];fraction=base['fraction'];ratio=base['ratio'];dN=variation['N'];dM=variation['M'];dfraction=variation['fraction'];floor=base['mu_floor'];E=mp.matrix(base['energy']);D=mp.matrix(n,1);mom=mp.matrix(n,4);dmom=mp.matrix(n,4);continuity=[];transversality=[];coefficients=[]
    for si in range(int(primal['segment_count'])):
        A=base['Q'].copy();dA=variation['Q'].copy();b=mp.matrix(n,1);db=mp.matrix(n,1);ms=[];mc=[];ks=[];kc=[];dms=[];dks=[];dkc=[];gamma=[];dgamma=[]
        probe=[exact(x) for x in (primal['energy_path'][si]+primal['energy_path'][si+1])/2]
        for j in range(n):
            a=base['ck']*mp.sqrt(2/N[j]);da=-a*dN[j]/(2*N[j]);g=base['ce']*mp.sqrt(N[j]/2);dg=g*dN[j]/(2*N[j]);raw=a*probe[j];assert raw>exact(1e-12)
            Pr=max(1,min(10,exact(6.6)*N[j]/max(previous[j]/max(floor,raw),exact(1e-12))));middle=1<Pr<10 and raw>floor and previous[j]/max(floor,raw)>exact(1e-12)
            if middle:ts=dts=mp.mpf(0);tc=previous[j]/(exact(6.6)*N[j]);dtc=-tc*dN[j]/N[j]
            elif 1<Pr<10:
                assert raw<floor
                ts=a/Pr;dts=da/Pr-ts*dN[j]/N[j];tc=dtc=mp.mpf(0)
            else:assert Pr in (1,10);ts=a/Pr;dts=da/Pr;tc=dtc=mp.mpf(0)
            if ts*probe[j]+tc<bg[j]:ks.append((1-fraction)*ts);dks.append((1-fraction)*dts-dfraction*ts);kc.append(fraction*bg[j]+(1-fraction)*tc);dkc.append(dfraction*(bg[j]-tc)+(1-fraction)*dtc)
            else:ks.append(ts);dks.append(dts);kc.append(tc);dkc.append(dtc)
            if j==n-1:ks[-1]=dks[-1]=kc[-1]=dkc[-1]=mp.mpf(0)
            active=raw>floor;ms.append(a if active else mp.mpf(0));dms.append(da if active else mp.mpf(0));mc.append(mp.mpf(0) if active else floor);gamma.append(g);dgamma.append(dg)
            A[j,j]+=M[j]*ms[-1]-ratio*N[j]*ks[-1]-g;dA[j,j]+=dM[j]*ms[-1]+M[j]*dms[-1]-ratio*(dN[j]*ks[-1]+N[j]*dks[-1])-dg
            b[j]=M[j]*mc[-1]+base['eke_rate'][j]-ratio*N[j]*kc[-1];db[j]=dM[j]*mc[-1]-ratio*(dN[j]*kc[-1]+N[j]*dkc[-1])
        coefficients.append((A,b,ms,mc,ks,kc))
        duration=exact(primal['segment_dt'][si]);G=mp.matrix(2*n+1,2*n+1)
        for j in range(n):
            for k in range(n):G[j,k]=A[j,k];G[n+j,k]=dA[j,k];G[n+j,n+k]=A[j,k]
            G[j,2*n]=b[j];G[n+j,2*n]=db[j]
        new=mp.expm(G*duration)*mp.matrix(list(E)+list(D)+[mp.mpf(1)]);newE=mp.matrix(list(new)[:n]);newD=mp.matrix(list(new)[n:2*n]);I=mp.lu_solve(A,newE-E-b*duration);J=mp.lu_solve(A,newD-D-dA*I-db*duration)
        for j in range(n):
            vals=(I[j],ms[j]*I[j]+mc[j]*duration,ks[j]*I[j]+kc[j]*duration,gamma[j]*I[j]);dvals=(J[j],ms[j]*J[j]+dms[j]*I[j],ks[j]*J[j]+dks[j]*I[j]+dkc[j]*duration,gamma[j]*J[j]+dgamma[j]*I[j])
            for k in range(4):mom[j,k]+=vals[k];dmom[j,k]+=dvals[k]
        E,D=newE,newD
    for si in range(len(coefficients)-1):
        event=mp.matrix([exact(x) for x in primal['energy_path'][si+1]]);A,b,ms,mc,ks,kc=coefficients[si];C,c,ns,nc,ls,lc=coefficients[si+1];left=A*event+b;right=C*event+c;scale=max(abs(left[j])+abs(right[j])+abs(M[j]*(ms[j]*event[j]+mc[j]))+ratio*N[j]*abs(ks[j]*event[j]+kc[j])+base['eke_rate'][j] for j in range(n));continuity.append(float(max(abs(left[j]-right[j]) for j in range(n))/scale));continuity.append(float(max(abs(ms[j]*event[j]+mc[j]-ns[j]*event[j]-nc[j]) for j in range(n))/max(ms[j]*event[j]+mc[j] for j in range(n))));continuity.append(float(max(abs(ks[j]*event[j]+kc[j]-ls[j]*event[j]-lc[j]) for j in range(n))/max(ks[j]*event[j]+kc[j] for j in range(n))))
        for j in range(n):
            if primal['segment_event_threshold'][si,j]>0:transversality.append(float(-left[j]/scale))
    values=dict(end=list(E),**{key:[mom[j,k]/base['total'] for j in range(n)] for k,key in enumerate(('mean','mean_mu','mean_kh','heat'))});tangent=dict(end=list(D),**{key:[dmom[j,k]/base['total'] for j in range(n)] for k,key in enumerate(('mean','mean_mu','mean_kh','heat'))});diagnostics=dict(MP_augmented_exponentials=len(coefficients),maximum_event_continuity_gap=max(continuity,default=0.),minimum_event_transversality=min(transversality,default=1.))
    return values,tangent,diagnostics
