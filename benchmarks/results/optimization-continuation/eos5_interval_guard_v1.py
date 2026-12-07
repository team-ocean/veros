"""Same original negative ray, certified affine-cell interval guard."""
from pathlib import Path
import hashlib,json,time,traceback,sys
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
from eos5_event_float64_v2 import integrate
from eos5_history_reference_v3 import reference_mapping
B=Path(__file__).resolve().parent;SP=B/'eos5-interval-guard-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-interval-guard-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',checks=[],prepared_integrations=0,MP_references=0,CN_solves=0,EOS_calls=0,root_evaluations=0,ODE_integrations=0,native_steps=0,AD_calls=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
try:
 checked(SPEC['producer'])
 for v in SPEC['sources']:checked(v)
 parent=load(SPEC['compiled_primal']);source_spec=load(parent['specification']);point=arrays(source_spec['point']);args=arrays(parent['compiled_inputs']);s=dict(load(source_spec['historical_parent'])['response_settings']);s.update(dt_mom=float(args['total']),dt_tracer=float(args['total']*args['ratio']));prepared=dict(n=len(args['N']),N=args['N'],N1=point['Nnew'].astype(float),M=args['M'],Q=args['Q'],bg=args['bg'],fraction=args['fraction'],ratio=args['ratio'],source0=point['source0'].astype(float));data=dict(energy=np.exp(-.001)*args['energy'],previous_source=args['previous'],h=args['h'],eke_rate=args['eke_rate']);report['prepared_integrations']=1;save();v=integrate(prepared,data,s);np.savez_compressed(OUT/'fields.npz',**v);report['fields']=ref(OUT/'fields.npz');check(v['continuous_branch_certified'],'continuous branch certificate');report.update(all_decreasing=v['monotonicity_certified'],segments=v['segment_count'],stage_minimum=v['stage_minimum']);report['MP_references']=1;save();oracle,comparisons,relative,event=reference_mapping(v,data['energy'],data,s,args['bg'],float(args['total']));np.savez_compressed(OUT/'reference.npz',**oracle);report.update(reference=ref(OUT/'reference.npz'),original_moment_comparisons=comparisons,relative_mapping_error=max(relative),maximum_event_gap=event);save();check(all(x['passed'] for x in comparisons),'original independent80digitmoments');check(max(relative)<=1e-13 and event<=1e-13,'original mapping/eventaccuracy');report.update(status='verified',same_failed_negative_ray_verified=True,scope='One unchangedoriginalnegative.001incominglogenergy point;continuousaffine-cellboundspermitmixedsignenergy derivativeswhen no upwardeventoccurs. Originalmoment/mapping/eventcriteria. Roundoffexpandedeligibilityboundsarepracticalfloat64bounds,notgeneralvalidatedintervalarithmeticproof. Nophysics/radius/tolerancechange.')
except Exception as exc:
 if hasattr(exc,'certificate'):
  p=OUT/'failed-certificate.npz';np.savez_compressed(p,**exc.certificate);report['failed_certificate']=ref(p)
 report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','same_failed_negative_ray_verified','all_decreasing','segments','relative_mapping_error','maximum_event_gap','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
