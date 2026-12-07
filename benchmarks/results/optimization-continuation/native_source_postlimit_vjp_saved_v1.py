"""Verify discrete-adjoint composition and complete replay from saved arrays."""
from pathlib import Path
import json,hashlib,time,traceback
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'native-source-postlimit-vjp-saved-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-source-postlimit-vjp-saved-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],native_evaluations=0,AD_calls=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def equal(a,b):return a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a)
try:
 checked(SPEC['producer']);phases=[load(v) for v in SPEC['phases']];finite=load(SPEC['finite']);jvp=load(SPEC['jvp']);check(finite['postlimit_cumulative_finite_prediction_verified'] and jvp['changed_source_cumulative_JVP_staged_checks_verified'],'changed-map physical and original signed finite prerequisites')
 post=load(SPEC['postlimit_JVP']);check(post['postlimit_cumulative_JVP_staged_checks_verified'],'post-limit complete tangent retained');products=jvp['cases']+post['cases']
 for index,p in enumerate(phases):
  check(p['status']=='measured' and p.get('complete_cumulative_tail_VJP_verified',p.get('complete_native_physical_work_VJP_verified')),'verified phase reverse')
  gradient=read(p['gradient']);check(len(gradient)==164 and all(np.isfinite(v).all() for v in gradient.values()) and equal(gradient,read(p['captured_raw_gradient'])),'all164finite raw cotangents preserved')
  check(len(p['replay_bitwise_parity'])==176 and all(p['replay_bitwise_parity'].values()) and equal(read(p['endpoint']),read(p['captured_raw_endpoint'])),'all176fields replay and raw endpoint match')
  ordinary=load(products[index]['ordinary_native']);check(equal(read(p['initial']),read(ordinary['initial'])) and equal(read(p['endpoint']),read(ordinary['endpoint'])),'saved actual176field ordinary checkpoint replay');stats=p['statistics'];check(all(stats[k]==1 for k in ('forward_steps','recomputed_steps','reverse_steps')),'one checkpoint forward recompute reverse per phase')
  if index<3:
   following=phases[index+1];check(equal(read(p['endpoint']),read(following['initial'])),'exact176field adjoint phase connection');check(equal(read(p['downstream_gradient']),read(following['gradient'])),'exact164field downstream gradient connection');check(p['auxiliary_objective_is_physical_work'] is False,'linear auxiliary objective value excluded from physical work')
 direction=read(jvp['cases'][0]['incoming_tangent']);gradient=read(phases[0]['gradient']);check(direction.keys()==gradient.keys(),'complete initial circulation seed contraction');reverse=sum(np.sum(gradient[n].astype(L)*direction[n].astype(L)) for n in gradient);forward=L(finite['native_work_gradient_J']);report.update(cumulative_reverse_derivative_J=float(reverse),cumulative_forward_derivative_J=float(forward),transpose_absolute_error_J=float(abs(reverse-forward)),physical_cumulative_baseline_work_J=finite['cumulative_baseline_work_J'],per_phase_contractions_J=[p['physical_work_derivative_J'] for p in phases],initial_gradient=phases[0]['gradient'],complete_floating_gradient_fields=164,complete_replayed_fields=176)
 check(np.isclose(reverse,forward,rtol=SPEC['criteria']['transpose_rtol'],atol=SPEC['criteria']['transpose_atol']),'original cumulative forward reverse contraction')
 for row in finite['grouped_FD']:check(np.isclose(reverse,L(row['work_FD_J']),rtol=SPEC['criteria']['FD_relative'],atol=SPEC['criteria']['FD_absolute']),'original cumulative signed work differences at both radii')
 check(sum(p['native_evaluations'] for p in phases)==4 and sum(p['AD_calls'] for p in phases)==4,'four changed-objective driver reverse requests')
 report.update(status='verified',complete_cumulative_native_work_reverse_and_replay_verified=True,scope='Frozen time-accurate V19instantaneous-viscosity source/probe7continuity across four intervals through the first post-limit near-depleted-bank interval. Complete initial164floating physical cumulative-work cotangents are finite; exact176field replay and164field cotangent transfer link every phase. Original circulation contraction matches staged forward derivative and original actual signed work differences. Auxiliary adjoint-objective scalar values are excluded from physical cumulative work. No arbitrary near-zero-bank input derivative accuracy, normalized adaptive diagnostic accuracy, four-interval time/spatial accuracy beyond separately retained three-interval results, longer-horizon, inference or production adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','complete_cumulative_native_work_reverse_and_replay_verified','cumulative_reverse_derivative_J','transpose_absolute_error_J','error')}))
if report['status']!='verified':raise SystemExit(1)
