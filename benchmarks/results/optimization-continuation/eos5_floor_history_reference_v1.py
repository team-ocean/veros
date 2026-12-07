"""Independent floor-history moments with interval branch proof."""
import numpy as np
import mpmath as mp
from eos5_column_reference_v2 import exact

def reference_mapping(v, energy0, data, s, bg, dt):
    mp.mp.dps=80
    n=len(energy0);N=list(map(exact,v['N']));M=list(map(exact,v['M']));Q=mp.matrix([[exact(x) for x in row] for row in v['Q']]);initial=mp.matrix(list(map(exact,energy0)));nu=exact(s['kappaM_min']);ck=exact(s['c_k']);ce=exact(s['c_eps']);fraction=exact(v['fraction']);ratio=exact(s['dt_tracer'])/exact(dt);total=exact(dt)
    Pr=[max(mp.mpf(1),min(mp.mpf(10),exact(6.6)*N[j]/max(exact(data['previous_source'][j])/nu,exact(1e-12)))) for j in range(n)]
    assert all(x==10 for x in Pr), 'independentcandidatePrandtl10branch'
    a=[ck*mp.sqrt(2/x) for x in N];gamma=[ce*mp.sqrt(x/2) for x in N];slope=[(1-fraction)*a[j]/Pr[j] if j<n-1 else mp.mpf(0) for j in range(n)];constant=[fraction*exact(bg[j]) if j<n-1 else mp.mpf(0) for j in range(n)];A=Q-mp.diag([ratio*N[j]*slope[j]+gamma[j] for j in range(n)]);b=mp.matrix([M[j]*nu+exact(data['eke_rate'][j])-ratio*N[j]*constant[j] for j in range(n)])
    assert min(b)>=0 and all(A[i,j]>=0 for i in range(n) for j in range(n) if i!=j) and all(sum(A[i,j] for j in range(n))<0 for i in range(n)), 'independentstablefloorcomparison'
    eq=mp.lu_solve(A,-b);lower_factor=min(mp.mpf('.5'),min(initial[j]/eq[j] for j in range(n))/2);upper_factor=max(mp.mpf(2),2*max(initial[j]/eq[j] for j in range(n)));lo=lower_factor*eq;hi=upper_factor*eq;ell=exact(s['mxl_min']);hmin=exact(s['column_minimum_layer_thickness'])
    assert min(eq)>0 and all(lo[j]<=initial[j]<=hi[j] and lo[j]>N[j]*ell**2/2 and hi[j]<N[j]*hmin**2/2 and a[j]*hi[j]<nu for j in range(n)) and all(a[j]*hi[j]/Pr[j]<exact(bg[j]) for j in range(n-1)), 'independentfloorfree-lengthbackgroundinterval'
    steady=mp.lu_solve(A,b);end=mp.expm(A*total)*(initial+steady)-steady;integral=mp.lu_solve(A,end-initial-b*total);mean=integral/total
    values=dict(end=list(end),mean=list(mean),mean_mu=[nu]*n,mean_kh=[constant[j]+slope[j]*mean[j] for j in range(n)],heat=[gamma[j]*mean[j] for j in range(n)])
    reference={k:np.asarray(list(map(str,val))) for k,val in values.items()};comparisons=[];relative=[]
    for k,val in values.items():
        errors=[abs(exact(v[k][j])-val[j]) for j in range(n)];bounds=[mp.mpf('1e-16')+mp.mpf('1e-11')*abs(val[j]) for j in range(n)];comparisons.append(dict(moment=k,passed=all(x<=y for x,y in zip(errors,bounds)),maximum_absolute_error=float(max(errors))))
        if k in ('mean_mu','mean_kh'):relative.extend(float(abs(mp.log(exact(v[k][j])/val[j]))) for j in range(n if k=='mean_mu' else n-1))
    return reference,comparisons,relative,0.
