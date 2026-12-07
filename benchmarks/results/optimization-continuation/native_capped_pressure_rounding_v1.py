"""Saved pressure forcing and velocity-rounding discriminator."""
from pathlib import Path
import json,hashlib,time,traceback
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'native-capped-pressure-rounding-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'native-capped-pressure-rounding-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',native_evaluations=0,AD_calls=0,cases=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def read(v):
 assert ref(v['path'])==v
 with np.load(v['path'],allow_pickle=False) as z:return {k:z[k] for k in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
try:
 raw=json.loads(Path(S['native']['path']).read_text());assert ref(S['native']['path'])==S['native'];a=read(raw['initial']);b=read(raw['endpoint']);s=raw['settings'];r=(slice(2,-2),slice(2,-2));t0,t1,tm=int(a['tau']),int(b['tau']),int(a['taum1']);dt=L(s['dt_mom']);g=L(s['grav']);h=a['dzt'].astype(L);H=np.sum(h);dx=L(a['dxt'][2]);psi=b['psi'][r][:,:,t1].astype(L);psiold=a['psi'][r][:,:,t0].astype(L);u=b['u'][r][:,:,:,t1].astype(L);w=b['w'][r][:,:,-1,t1].astype(L);grad=(np.roll(psi,-1,axis=0)-psi)/dx;D=lambda flux:(flux-np.roll(flux,1,axis=0))/dx;wanted=(psi-psiold)/(g*dt);bound=500*L(np.finfo(float).eps)*np.max(abs(b['w'][r][:,:,:,t1].astype(L)));exact_continuity=-D(np.sum(u*h,axis=-1));vertical_rounding=w-exact_continuity;report.update(saved_surface_error=float(np.max(abs(w-wanted))),original_surface_bound=float(bound),vertical_velocity_rounding=float(np.max(abs(vertical_rounding))),surface_scale=float(np.max(abs(wanted))))
 old=a['u'][r][:,:,:,t0];mix=b['du_mix'][r];adv=(1.5+s['AB_eps'])*b['du'][r][:,:,:,t0]-(.5+s['AB_eps'])*a['du'][r][:,:,:,tm];star64=old+s['dt_mom']*(mix+adv);starLD=old.astype(L)+dt*(mix.astype(L)+adv.astype(L));stage64=b['research_capped_stage_u'][r]+s['dt_mom']*adv
 for label,star in [('native-expression-float64',star64.astype(L)),('native-expression-longdouble',starLD),('saved-friction-plus-explicit-float64',stage64.astype(L))]:
  for reduction in ('exact-longdouble','float64-numpy','float64-balanced'):
   if reduction=='exact-longdouble':flux=np.sum(star*h,axis=-1)
   else:
    product=star.astype(float)*np.asarray(h,dtype=float)
    flux=(np.sum(product,axis=-1) if reduction=='float64-numpy' else (product[...,0]+product[...,1])+(product[...,2]+product[...,3])).astype(L)
   pressure_defect=-D(flux)+dt*D(H*grad)-wanted;update_defect=-D(np.sum((u-star+dt*grad[...,None])*h,axis=-1));reconstructed=pressure_defect+update_defect+vertical_rounding;assert np.max(abs(reconstructed-(w-wanted)))<L('1e-18') if reduction=='exact-longdouble' else True
   # Diagnostic conservative accumulation: preserve the declared rounded provisional transport, compensate pressure-update transport rounding in the smallest-magnitude layer.
   desired=flux-dt*H*grad;corrected=np.asarray(u,dtype=float).copy();level=np.argmin(abs(corrected),axis=-1)
   for _ in range(2):
    error=desired-np.sum(corrected.astype(L)*h,axis=-1);ii,jj=np.indices(level.shape);corrected[ii,jj,level]=np.asarray(corrected[ii,jj,level].astype(L)+error/h[level],dtype=float)
   candidate=-D(np.sum(corrected.astype(L)*h,axis=-1));error=np.max(abs(candidate-wanted));report['cases'].append(dict(provisional=label,transport_reduction=reduction,pressure_equation_defect=float(np.max(abs(pressure_defect))),velocity_reconstruction_defect=float(np.max(abs(update_defect))),corrected_surface_error=float(error),original_bound_passed=bool(error<=bound),maximum_velocity_change=float(np.max(abs(corrected.astype(L)-u)))))
 report.update(status='measured',scope='Saved-field floating-point arithmetic discriminator only. Reconstructed provisional fields/reduction trees are labelled hypotheses; no claim they reproduce the fused native compiler intermediates exactly. A diagnostic corrected velocity is not a new native run or physical acceptance. If a transport/reconstruction candidate predicts the unchanged gate, verify exact native intermediates before a timestep fix.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps(report))
if report['status']!='measured':raise SystemExit(1)
