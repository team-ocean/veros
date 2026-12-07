"""Verify the complete structural-case reverse from retained arrays."""
from pathlib import Path
import hashlib,json,time,traceback
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'native-meridional-control-reverse-saved-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-meridional-control-reverse-saved-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],native_evaluations=0,AD_calls=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def equal(a,b):return a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a)
try:
 checked(SPEC['producer']);reverse=load(SPEC['reverse']);batch=load(SPEC['batch']);finite=load(SPEC['finite']);check(reverse['status']=='measured' and reverse['complete_native_physical_work_VJP_verified'] and finite['meridional_amplitude_finite_prediction_verified'],'new2Dreverseandoriginalfiniteprerequisites');reverse_spec=load(reverse['specification']);batch_spec=load(batch['specification']);checked(reverse['producer']);checked(batch['producer'])
 for source in reverse_spec['sources']+batch_spec['sources']:checked(source)
 check(reverse['settings']==batch['settings'],'retained reverse uses exactly the same settings')
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(reverse['provenance'][name]==batch['provenance'][name],'retained reverse runtime compatibility '+name)
 objective=read(reverse['objective'])['value'];check(abs(L(objective)-L(finite['cumulative_baseline_work_J']))<=L('.01'),'same retained physical mixing-work objective and units')
 g=read(reverse['gradient']);seed=read(batch['jvp']['incoming_tangent']);baseline=load(batch['baseline_native']);check(len(g)==len(seed)==164 and g.keys()==seed.keys() and all(np.isfinite(v).all() for v in g.values()) and equal(g,read(reverse['captured_raw_gradient'])),'all164finite input cotangents and raw capture');check(len(read(reverse['endpoint']))==176 and equal(read(reverse['initial']),read(baseline['initial'])) and equal(read(reverse['endpoint']),read(baseline['endpoint'])) and equal(read(reverse['endpoint']),read(reverse['captured_raw_endpoint'])),'actual176fieldbitwiseinitialandcheckpointreplay');stats=reverse['statistics'];check(all(stats[n]==1 for n in ('forward_steps','recomputed_steps','reverse_steps')),'one forward,recomputeandreverse');value=sum(np.sum(g[n].astype(L)*seed[n].astype(L)) for n in g);target=L(batch['native_work_derivative_J']);report.update(physical_work_derivative_J=float(value),forward_work_derivative_J=float(target),forward_reverse_absolute_error_J=float(abs(value-target)),complete_input_fields=164,complete_replayed_fields=176);check(np.isclose(value,target,rtol=SPEC['criteria']['transpose_rtol'],atol=SPEC['criteria']['transpose_atol']),'original meridional-amplitude forward/reverse criterion')
 for row in finite['grouped_FD']:check(np.isclose(value,L(row['work_FD_J']),rtol=SPEC['criteria']['FD_relative'],atol=SPEC['criteria']['FD_absolute']),'original actualwork differencesatbothradii')
 check(reverse['native_evaluations']==reverse['AD_calls']==1,'one retained complete-input reverse request,not repeated');report.update(status='verified',meridional_amplitude_reverse_contraction_verified=True,scope='The retained complete physical-work input gradient is contracted with the new meridional-amplitude seed at its exact accepted64x2x4oneHinput. Source hashes,settings,runtime,objective,164finite rawcotangents and176bitwise checkpoint fields are checked. Contraction agrees with the new forward derivative and both actual signed radii. No new model or reverse call. No spatial transfer of the new control,longer-horizon,inference or adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','meridional_amplitude_reverse_contraction_verified','physical_work_derivative_J','error')}))
if report['status']!='verified':raise SystemExit(1)
