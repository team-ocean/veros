"""Backend and high-precision checks for saved face-prefix continuity."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
from decimal import Decimal as D,localcontext
import hashlib,json,time,traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax,jax.numpy as jnp
import numpy as np
from compensated_face_prefix_v2 import continuity
B=Path(__file__).resolve().parent;SP=B/'native-face-prefix-continuity-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-face-prefix-continuity-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],cases=[],native_model_steps=0,AD_calls=0,reference_ODE_integrations=0,native_kernel_calls=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def dec(v):return D.from_float(float(v))
def exact(b,t):
    result=np.zeros((64,2,4))
    with localcontext() as context:
        context.prec=80
        for x in range(64):
            i=x+2
            for y in range(2):
                j=y+2;east=west=north=south=D(0)
                for k in range(4):
                    h=dec(b['dzt'][k]);east+=h*dec(b['u'][i,j,k,t]);west+=h*dec(b['u'][i-1,j,k,t]);north+=h*dec(b['v'][i,j,k,t]);south+=h*dec(b['v'][i,j-1,k,t]);result[x,y,k]=float(-((east-west)/(dec(b['cost'][j])*dec(b['dxt'][i]))+(dec(b['cosu'][j])*north-dec(b['cosu'][j-1])*south)/(dec(b['cost'][j])*dec(b['dyt'][j]))))
    return result
def volume(w,area):
    rate=np.sum(w[...,-1].astype(L)*area);bound=500*L(np.finfo(float).eps)*np.sum(abs(w[...,-1].astype(L)*area));return dict(rate_m3_s=float(rate),bound_m3_s=float(bound),error_to_bound=float(abs(rate)/bound),passed=bool(abs(rate)<=bound))
try:
    checked(SPEC['producer']);checked(SPEC['helper']);check(load(SPEC['reference_mechanism'])['native_volume_failure_and_high_precision_face_prefix_remedy_verified'],'eighty-digit remedy prerequisite');compiled=jax.jit(lambda *args:continuity(jnp,*args,barrier=jax.lax.optimization_barrier));r=(slice(2,-2),slice(2,-2));eps=L(np.finfo(float).eps)
    for row in SPEC['cases']:
        raw=load(row['native']);a,b=read(raw['initial']),read(raw['endpoint']);t=int(b['tau']);check(len(a)==len(b)==176 and np.all(b['maskW'][r]==1),'complete fully wet research state');args=[b['u'][...,t],b['v'][...,t]]+[b[n] for n in ('dzt','dxt','dyt','cost','cosu','maskW')];numpy=continuity(np,*args);device=compiled(*map(jnp.asarray,args));jax.block_until_ready(device);device=np.asarray(device);report['native_kernel_calls']+=2;target=exact(b,t);bound=500*eps*np.max(abs(target.astype(L)));area=b['area_t'][r].astype(L);results={}
        p=OUT/(row['label']+'-precheck.npz');np.savez_compressed(p,numpy=numpy,jax=device,reference_physical=target);report['pending_case']=dict(label=row['label'],arrays=ref(p),backend_maximum_difference=float(np.max(abs(numpy-device))));save()
        check(np.array_equal(numpy,device),'NumPy and JAX64bitwise kernel parity')
        for backend,value in [('numpy',numpy),('jax',device)]:
            physical=value[r];error=float(np.max(abs(physical.astype(L)-target.astype(L))));v=volume(physical,area);psi=(b['psi'][r][:,:,t].astype(L)-a['psi'][r][:,:,int(a['tau'])].astype(L))/(L(raw['settings']['grav'])*L(raw['settings']['dt_mom']));surface_error=float(np.max(abs(physical[...,-1].astype(L)-psi)));free_bound=float(500*eps*np.max(abs(physical.astype(L))));results[backend]=dict(high_precision_error_m_s=error,original_local_bound_m_s=float(bound),volume=v,free_surface_error_m_s=surface_error,original_free_surface_bound_m_s=free_bound);check(np.isfinite(value).all() and value.dtype==np.float64 and error<=bound and v['passed'] and surface_error<=free_bound,'original local/global/free-surface precision '+backend)
        p=OUT/(row['label']+'.npz');np.savez_compressed(p,numpy=numpy,jax=device,reference_physical=target);report['cases'].append(dict(label=row['label'],native=row['native'],stored_volume=volume(b['w'][r][...,t],area),backends=results,arrays=ref(p)));save()
    check(len(report['cases'])==4 and report['native_kernel_calls']==8,'four saved cases two backends only');check(not report['cases'][0]['stored_volume']['passed'],'actual captured counterexample remains failed');report.update(status='verified',compensated_face_prefix_saved_backends_verified=True,scope='Four saved512wet-node states only. Pure NumPy and compiled JAX64bitwise agree and match independently recomputed80digit face-prefix continuity at original500epsilonlocal/global/free-surface bounds. Native pressure/velocity/source fields unchanged. No full-model rerun,topology/partial-cell,AD or production-readiness claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','compensated_face_prefix_saved_backends_verified','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
