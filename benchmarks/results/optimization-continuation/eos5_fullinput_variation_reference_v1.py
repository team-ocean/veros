"""Independent 80-digit variational equations for the prepared full-input ray."""
import numpy as np
import mpmath as mp


def reference(args, coefficients, primal):
    mp.mp.dps = 80
    exact = lambda x: mp.mpf(float(x))
    names = ('N','Q','M','bg','fraction','ratio','energy','previous','h','eke_rate','total','ck','ce','mxl_min','mu_floor','mu_max')
    c = dict(zip(names, map(exact, coefficients)))
    v = {k: ([exact(x) for x in args[k]] if args[k].ndim == 1 else exact(args[k])) for k in names if k != 'Q'}
    Q = mp.matrix([[exact(x) for x in row] for row in args['Q']])
    n = len(v['N']);total=v['total'];dtotal=c['total']*total
    E=mp.matrix(v['energy']);D=c['energy']*E
    moments=mp.matrix(n,4);dmoments=mp.matrix(n,4)
    count=int(primal['segment_count']);margin=[]
    for si in range(count):
        probe=[exact(x) for x in (primal['energy_path'][si]+primal['energy_path'][si+1])/2]
        A=Q.copy();dA=c['Q']*Q;b=mp.matrix(n,1);db=mp.matrix(n,1)
        ms=[];mc=[];ks=[];kc=[];dms=[];dmc=[];dks=[];dkc=[];gammas=[];dgammas=[]
        for j in range(n):
            N=v['N'][j];M=v['M'][j];previous=v['previous'][j];bg=v['bg'][j];fraction=v['fraction'];ratio=v['ratio'];floor=v['mu_floor']
            a=v['ck']*mp.sqrt(2/N);da=a*(c['ck']-c['N']/2);gamma=v['ce']*mp.sqrt(N/2);dgamma=gamma*(c['ce']+c['N']/2);raw=a*probe[j]
            # This reference deliberately supports only the observed raw>epsilon branch.
            assert raw>exact(1e-12)
            Ri=N/max(previous/raw,exact(1e-12));Pr=max(1,min(10,exact(6.6)*Ri));middle=1<Pr<10 and previous/raw>exact(1e-12)
            if middle:ts=mp.mpf(0);dts=mp.mpf(0);tc=previous/(exact(6.6)*N);dtc=tc*(c['previous']-c['N'])
            else:
                assert Pr in (1,10)
                ts=a/Pr;dts=da/Pr;tc=dtc=mp.mpf(0)
            if ts*probe[j]+tc<bg:
                ks.append((1-fraction)*ts);dks.append((1-fraction)*dts-fraction*c['fraction']*ts)
                kc.append(fraction*bg+(1-fraction)*tc);dkc.append(fraction*c['fraction']*(bg-tc)+fraction*bg*c['bg']+(1-fraction)*dtc)
            else:ks.append(ts);dks.append(dts);kc.append(tc);dkc.append(dtc)
            if j==n-1:ks[-1]=dks[-1]=kc[-1]=dkc[-1]=mp.mpf(0)
            if raw>floor:ms.append(a);dms.append(da);mc.append(mp.mpf(0));dmc.append(mp.mpf(0))
            else:ms.append(mp.mpf(0));dms.append(mp.mpf(0));mc.append(floor);dmc.append(floor*c['mu_floor'])
            gammas.append(gamma);dgammas.append(dgamma)
            A[j,j]+=M*ms[-1]-ratio*N*ks[-1]-gamma
            dA[j,j]+=M*(c['M']*ms[-1]+dms[-1])-ratio*N*((c['ratio']+c['N'])*ks[-1]+dks[-1])-dgamma
            b[j]=M*mc[-1]+v['eke_rate'][j]-ratio*N*kc[-1]
            db[j]=M*(c['M']*mc[-1]+dmc[-1])+v['eke_rate'][j]*c['eke_rate']-ratio*N*((c['ratio']+c['N'])*kc[-1]+dkc[-1])
        duration=exact(primal['segment_dt'][si]);G=mp.matrix(2*n+1,2*n+1)
        for j in range(n):
            for k in range(n):G[j,k]=A[j,k];G[n+j,k]=dA[j,k];G[n+j,n+k]=A[j,k]
            G[j,2*n]=b[j];G[n+j,2*n]=db[j]
        state=mp.matrix(list(E)+list(D)+[mp.mpf(1)]);next_state=mp.expm(G*duration)*state
        newE=mp.matrix(list(next_state)[:n]);newD=mp.matrix(list(next_state)[n:2*n]);I=mp.lu_solve(A,newE-E-b*duration);J=mp.lu_solve(A,newD-D-dA*I-db*duration)
        for j in range(n):
            values=(I[j],ms[j]*I[j]+mc[j]*duration,ks[j]*I[j]+kc[j]*duration,gammas[j]*I[j])
            derivatives=(J[j],ms[j]*J[j]+dms[j]*I[j]+dmc[j]*duration,ks[j]*J[j]+dks[j]*I[j]+dkc[j]*duration,gammas[j]*J[j]+dgammas[j]*I[j])
            for k in range(4):moments[j,k]+=values[k];dmoments[j,k]+=derivatives[k]
        E,D=newE,newD
    D+=(A*E+b)*dtotal
    for j in range(n):
        final=(E[j],ms[j]*E[j]+mc[j],ks[j]*E[j]+kc[j],gammas[j]*E[j])
        for k in range(4):dmoments[j,k]=(dmoments[j,k]+final[k]*dtotal)/total-moments[j,k]*dtotal/total**2
    return dict(end=np.array([str(x) for x in D]),**{key:np.array([str(dmoments[j,k]) for j in range(n)]) for k,key in enumerate(('mean','mean_mu','mean_kh','heat'))})
