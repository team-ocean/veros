"""Independent80digitpiecewisephysicalcolumnreference."""
import numpy as np
import mpmath as mp
def reference_mapping(v,energy0,data,s,bg,dt):
    n=len(energy0)
    mp.mp.dps=80;Em=mp.matrix([mp.mpf(float(x)) for x in energy0]);mom=mp.matrix(np.zeros((n,4)).tolist());events=[];N=v['N'];Q=v['Q'];M=v['M'];fraction=mp.mpf(str(v['fraction']));r=mp.mpf(s['dt_tracer'])/mp.mpf(dt);am=[mp.mpf(s['c_k'])*mp.sqrt(2/mp.mpf(float(x))) for x in N];gm=[mp.mpf(s['c_eps'])*mp.sqrt(mp.mpf(float(x))/2) for x in N]
    for segment,duration in enumerate(v['segment_dt']):
     t=mp.mpf(str(duration));Am=mp.matrix([[mp.mpf(float(x)) for x in row] for row in Q]);bm=mp.matrix(n,1);ms=[];mc=[];ks=[];kc=[]
     for j in range(n):
      ms.append(am[j] if v['segment_mu_active'][segment,j] else mp.mpf(0));mc.append(mp.mpf(0) if v['segment_mu_active'][segment,j] else mp.mpf(s['kappaM_min']));ks.append(am[j]/10 if v['segment_heat_above'][segment,j] else (1-fraction)*am[j]/10);kc.append(mp.mpf(0) if v['segment_heat_above'][segment,j] else fraction*mp.mpf(float(bg[j])))
      if j==n-1:ks[-1]=kc[-1]=mp.mpf(0)
      Am[j,j]+=mp.mpf(float(M[j]))*ms[-1]-r*mp.mpf(float(N[j]))*ks[-1]-gm[j];bm[j]=mp.mpf(float(M[j]))*mc[-1]+mp.mpf(float(data['eke_rate'][j]))-r*mp.mpf(float(N[j]))*kc[-1]
     steady=mp.lu_solve(Am,bm);nextE=mp.expm(Am*t)*(Em+steady)-steady;integral=mp.lu_solve(Am,nextE-Em-bm*t)
     for j in range(n):mom[j,0]+=integral[j];mom[j,1]+=ms[j]*integral[j]+mc[j]*t;mom[j,2]+=ks[j]*integral[j]+kc[j]*t;mom[j,3]+=gm[j]*integral[j]
     if segment+1<len(v['segment_dt']):
      for j in range(n):
       if v['segment_mu_active'][segment,j] and not v['segment_mu_active'][segment+1,j]:events.append(float(abs(nextE[j]-mp.mpf(s['kappaM_min'])/am[j])/(mp.mpf(s['kappaM_min'])/am[j])))
       if v['segment_heat_above'][segment,j] and not v['segment_heat_above'][segment+1,j]:events.append(float(abs(nextE[j]-10*mp.mpf(float(bg[j]))/am[j])/(10*mp.mpf(float(bg[j]))/am[j])))
     Em=nextE
    reference=dict(end=np.array([str(x) for x in Em]),**{key:np.array([str(mom[j,c]/dt) for j in range(n)]) for c,key in enumerate(('mean','mean_mu','mean_kh','heat'))});comparisons=[];relative_mapping=[]
    for key in ('end','mean','mean_mu','mean_kh','heat'):
     exact=[mp.mpf(str(x)) for x in reference[key]];diff=np.array([float(mp.mpf(str(v[key][j]))-exact[j]) for j in range(n)]);expected=np.array([float(x) for x in exact]);passed=bool(np.all(abs(diff)<=1e-16+1e-11*abs(expected)));comparisons.append(dict(moment=key,passed=passed,maximum_absolute_error=float(np.max(abs(diff))),maximum_original_tolerance_fraction=float(np.max(abs(diff)/(1e-16+1e-11*abs(expected))))))
     if key in ('mean_mu','mean_kh'):
      indices=range(n) if key=='mean_mu' else range(n-1);relative_mapping.extend(float(abs(mp.log(mp.mpf(str(v[key][j]))/exact[j]))) for j in indices)
    return reference,comparisons,relative_mapping,max(events,default=0.)
