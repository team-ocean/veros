"""High-precision reconstruction of a captured continuity volume failure."""
from pathlib import Path
from decimal import Decimal as D,localcontext
import json,hashlib,time,traceback
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'native-viscosity-source-volume-saved-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-viscosity-source-volume-saved-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],native_evaluations=0,AD_calls=0,reference_ODE_integrations=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def dec(v):return D.from_float(float(v))
try:
 checked(SPEC['producer']);raw=load(SPEC['native']);audit=load(SPEC['failed_audit']);check(raw['status']=='measured' and audit['status']=='failed' and audit['checks'][-1]['name']=='original closed total native surface volume','captured native surface-volume failure');a,b=read(raw['initial']),read(raw['endpoint']);r=(slice(2,-2),slice(2,-2));t=int(b['tau']);old=b['w'][r][...,t];area=b['area_t'][r].astype(L);eps=L(np.finfo(float).eps);reference=np.zeros_like(old);check(np.all(b['maskW'][r]==1),'all512wet physical continuity nodes')
 with localcontext() as context:
  context.prec=80
  for x in range(64):
   i=x+2
   for y in range(2):
    j=y+2;east=west=north=south=D(0)
    for k in range(4):
     h=dec(b['dzt'][k]);east+=h*dec(b['u'][i,j,k,t]);west+=h*dec(b['u'][i-1,j,k,t]);north+=h*dec(b['v'][i,j,k,t]);south+=h*dec(b['v'][i,j-1,k,t]);u=(east-west)/(dec(b['cost'][j])*dec(b['dxt'][i]));v=(dec(b['cosu'][j])*north-dec(b['cosu'][j-1])*south)/(dec(b['cost'][j])*dec(b['dyt'][j]));reference[x,y,k]=float(-(u+v))
  exact_old=sum(dec(w)*dec(v) for w,v in zip(old[...,-1].ravel(),b['area_t'][r].ravel()))
 def volume(w):
  rate=np.sum(w[...,-1].astype(L)*area);bound=500*eps*np.sum(abs(w[...,-1].astype(L)*area));return dict(rate_m3_s=float(rate),original_bound_m3_s=float(bound),error_to_bound=float(abs(rate)/bound),passed=bool(abs(rate)<=bound))
 original=volume(old);corrected=volume(reference);check(not original['passed'] and abs(L(str(exact_old))-L(original['rate_m3_s']))<=L('1e-18'),'eighty-digit sum confirms genuine stored volume failure');check(corrected['passed'],'once-rounded high-precision face-prefix continuity satisfies original volume bound');interior_bound=500*eps*np.max(abs(reference.astype(L)));difference=float(np.max(abs(reference.astype(L)-old.astype(L))));check(difference<=interior_bound,'candidate stays within original local continuity precision');s=raw['settings'];psi=(b['psi'][r][:,:,t].astype(L)-a['psi'][r][:,:,int(a['tau'])].astype(L))/(L(s['grav'])*L(s['dt_mom']));surface_error=float(np.max(abs(reference[...,-1].astype(L)-psi)));surface_bound=float(500*eps*np.max(abs(reference.astype(L))));check(surface_error<=surface_bound,'original free-surface equation with reference continuity');p=OUT/'continuity-reference.npz';np.savez_compressed(p,stored_w=old,face_prefix_reference_w=reference);report.update(status='verified',native_volume_failure_and_high_precision_face_prefix_remedy_verified=True,stored_volume=original,eighty_digit_stored_rate_m3_s=str(exact_old),face_prefix_reference_volume=corrected,maximum_reference_change_m_s=difference,original_local_continuity_bound_m_s=float(interior_bound),reference_free_surface_error_m_s=surface_error,original_free_surface_bound_m_s=surface_bound,arrays=ref(p),scope='Saved512wet-node half-step only. Native stored surface volume genuinely fails unchanged500epsilonrelative budget. Mathematically equivalent continuity evaluates divergence after thickness-weighted face-prefix sums in80digit arithmetic,then rounds Wonce; it passes original global/local/free-surface checks. This is an independent reference remedy,not an implemented native64bit kernel or passing failed source-time batch. No source/tolerance/input change,ocean/ODE/ADrerun or production claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','native_volume_failure_and_high_precision_face_prefix_remedy_verified','stored_volume','face_prefix_reference_volume','error')}))
if report['status']!='verified':raise SystemExit(1)
