"""Independent decimal checks for native transport compensation."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import decimal,json,hashlib,time,traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from native_transport_compensation_v1 import weighted_sum,compensate
B=Path(__file__).resolve().parent;SP=B/'native-transport-compensation-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'native-transport-compensation-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',native_evaluations=0,AD_calls=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def read(v):
 assert ref(v['path'])==v
 with np.load(v['path'],allow_pickle=False) as z:return {k:z[k] for k in z.files}
try:
 assert ref(S['producer']['path'])==S['producer'] and ref(S['primitive']['path'])==S['primitive'];raw=json.loads(Path(S['native']['path']).read_text());a=read(raw['initial']);b=read(raw['endpoint']);r=(slice(2,-2),slice(2,-2));t=int(b['tau']);h=a['dzt'];u=b['u'][r][:,:,:,t];dt=np.longdouble(raw['settings']['dt_mom']);g=np.longdouble(raw['settings']['grav']);dx=np.longdouble(a['dxt'][2]);psi=b['psi'][r][:,:,t].astype(np.longdouble);grad=(np.roll(psi,-1,axis=0)-psi)/dx;target=dt*b['research_pressure_uloc'][r].astype(np.longdouble)-dt*np.sum(h.astype(np.longdouble))*grad
 rng=np.random.default_rng(19771);fixtures=np.concatenate((u.reshape(-1,4),rng.uniform(-4,4,(128,4)),np.zeros((1,4))),axis=0);compiled=jax.jit(weighted_sum);hi,lo=map(np.asarray,compiled(jnp.asarray(fixtures),jnp.asarray(h)));decimal.getcontext().prec=80;D=decimal.Decimal.from_float;errors=[]
 for values,high,low in zip(fixtures,hi,lo,strict=True):
  exact=sum((D(float(v))*D(float(w)) for v,w in zip(values,h,strict=True)),decimal.Decimal(0));errors.append(float(abs(exact-D(float(high))-D(float(low)))))
 assert max(errors)<=1e-25
 corrected=np.asarray(jax.jit(compensate)(jnp.asarray(u),jnp.asarray(h),jnp.asarray(target,dtype=jnp.float64)));L=np.longdouble;transport=np.sum(corrected.astype(L)*h.astype(L),axis=-1);surface=-(transport-np.roll(transport,1,axis=0))/dx;wanted=psi/(g*dt);bound=500*L(np.finfo(float).eps)*np.max(abs(b['w'][r][:,:,:,t].astype(L)));error=np.max(abs(surface-wanted));assert np.isfinite(corrected).all() and error<=bound
 p=OUT/'corrected.npz';np.savez_compressed(p,velocity=corrected,target=np.asarray(target),high=hi,low=lo);report.update(status='verified',decimal_cases=len(fixtures),maximum_decimal_weighted_sum_error=max(errors),candidate_surface_error_m_s=float(error),original_surface_bound_m_s=float(bound),maximum_velocity_change_m_s=float(np.max(abs(corrected.astype(L)-u.astype(L)))),arrays=ref(p),scope='Default compiled64bitJAX barriers/error-free transforms,actualnative64x2velocity and128 deterministic bounded stress columns pluszero. Independent80digitdecimal weighted-sum oracle. This is a transport-arithmetic check,not a corrected native timestep or a full-state derivative test.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP),seconds=time.perf_counter()-START);(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
if report['status']!='verified':raise SystemExit(1)
