"""Verify the complete structural-case reverse from retained arrays."""
from pathlib import Path
import hashlib,json,time,traceback
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'quadratic-heated-reverse-saved-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'quadratic-heated-reverse-saved-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],native_evaluations=0,AD_calls=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def equal(a,b):return a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a)
try:
 checked(SPEC['producer']);reverse=load(SPEC['reverse']);batch=load(SPEC['batch']);finite=load(SPEC['finite']);check(reverse['status']=='measured' and reverse['complete_native_physical_work_VJP_verified'] and finite['quadratic_heated_meridional_prediction_verified'],'new2Dreverseandoriginalfiniteprerequisites');g=read(reverse['gradient']);seed=read(batch['jvp']['incoming_tangent']);baseline=load(batch['baseline_native']);check(len(g)==len(seed)==164 and g.keys()==seed.keys() and all(np.isfinite(v).all() for v in g.values()) and equal(g,read(reverse['captured_raw_gradient'])),'all164finite input cotangents and raw capture');check(len(read(reverse['endpoint']))==176 and equal(read(reverse['initial']),read(baseline['initial'])) and equal(read(reverse['endpoint']),read(baseline['endpoint'])) and equal(read(reverse['endpoint']),read(reverse['captured_raw_endpoint'])),'actual176fieldbitwiseinitialandcheckpointreplay');stats=reverse['statistics'];check(all(stats[n]==1 for n in ('forward_steps','recomputed_steps','reverse_steps')),'one forward,recomputeandreverse');value=sum(np.sum(g[n].astype(L)*seed[n].astype(L)) for n in g);target=L(batch['native_work_derivative_J']);report.update(physical_work_derivative_J=float(value),forward_work_derivative_J=float(target),forward_reverse_absolute_error_J=float(abs(value-target)),complete_input_fields=164,complete_replayed_fields=176);check(np.isclose(value,target,rtol=SPEC['criteria']['transpose_rtol'],atol=SPEC['criteria']['transpose_atol']),'original nonlinear meridional forward/reverse contraction')
 for row in finite['grouped_FD']:check(np.isclose(value,L(row['work_FD_J']),rtol=SPEC['criteria']['FD_relative'],atol=SPEC['criteria']['FD_absolute']),'original actualwork differencesatbothradii')
 check(reverse['native_evaluations']==reverse['AD_calls']==1,'one new complete-inputreverse request');report.update(status='verified',quadratic_heated_reverse_and_replay_verified=True,scope='Accepted positiveheatforcingquadraticEOS2oneHcase with the centered-boundary policy. Fresh164finite raw inputcotangents,176fieldbitwise replay and original meridional contraction against forward and both actual signed radii. No cross-forcinggradient reuse,heat-forcing derivative,arbitrary-input/error-diagnostic precision,time/spatial,longer-horizon,inference or adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','quadratic_heated_reverse_and_replay_verified','physical_work_derivative_J','error')}))
if report['status']!='verified':raise SystemExit(1)
