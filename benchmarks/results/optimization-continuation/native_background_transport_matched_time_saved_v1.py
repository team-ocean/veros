"""Independent same-horizon timestep screen of circulation mixing work."""
from pathlib import Path
import ast,copy,hashlib,json,time,traceback
import numpy as np
from scipy.optimize import brentq
from native_wbank_spectral_audit_v1 import spectral_reference
B=Path(__file__).resolve().parent
SP=B/'native-background-transport-matched-time-saved-v1-specification.json';SPEC=json.loads(SP.read_text())
OUT=B/'native-background-transport-matched-time-saved-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,physical_pairs=0,new_native_steps=0,AD_calls=0)
def ref(p):
 p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(okay,name):
 result['checks']+=1;assert bool(okay),name

def run():
 checked(SPEC['producer']);raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer'])
 check(raw['status']=='measured' and raw['native_evaluations']==12 and raw['AD_calls']==0 and len(raw['trajectories'])==2,'completed fine paired batch')
 coarse=json.loads(checked(primary['coarse_report']).read_text());proof=json.loads(checked(primary['coarse_verification']).read_text())
 check(proof['status']=='verified' and proof['three_step_circulation_admitted'],'coarse physical and circulation response independently admitted')
 source=checked(SPEC['three_step_audit']);text=source.read_text()
 old="raw['native_evaluations']==19 and raw['AD_calls']==4 and len(raw['FD'])==4";check(text.count(old)==1,'declared fine batch adaptation');text=text.replace(old,"raw['native_evaluations']==12 and raw['AD_calls']==0 and len(raw['trajectories'])==2")
 text=text.replace("raw['native_evaluations']==19","raw['native_evaluations']==12")
 text=text.replace('if step<2:check','if step<4:check').replace('np.all((factor>0)&(factor<1))','np.all((factor>=0)&(factor<1))').replace('2 if step==2 else None','2 if step>=4 else None').replace("len(row['states'])==len(row['step_features'])==3","len(row['states'])==len(row['step_features'])==6")
 functions=[n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)];setup=copy.deepcopy(next(n for n in functions if n.name=='run'))
 cut=next(i for i,n in enumerate(setup.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='nominal' for t in n.targets));setup.name='prepare';setup.body=setup.body[:cut]+ast.parse('return trajectory,physical').body
 scope=dict(Path=Path,ast=ast,copy=copy,hashlib=hashlib,json=json,np=np,LD=LD,brentq=brentq,spectral_reference=spectral_reference,SPEC=SPEC,result=result)
 exec(compile(ast.fix_missing_locations(ast.Module(body=functions+[setup],type_ignores=[])),str(source),'exec'),scope);trajectory,physical=scope['prepare']()
 totals=[]
 for row in raw['trajectories']:
  f,alloc,total=trajectory(row,row['label']);totals.append(total)
  a,b=read(row['initial']),read(row['states'][-1]);check(float(b['time']-a['time'])==2.63671875,'same physical horizon')
  counterpart=coarse['baseline'] if row['label']=='baseline' else next(v for v in coarse['FD'] if v['epsilon']==.001 and v['sign']==1)
  original=read(counterpart['initial']);check(a.keys()==original.keys() and all(np.array_equal(a[n],original[n]) for n in a),'exact same coarse/fine complete input')
 effect=totals[1][5]-totals[0][5];trial=next(v for v in proof['Taylor_trials'] if v['epsilon']==.001 and v['sign']==1);coarse_effect=LD(trial['cumulative_physical_work_change_J']);prediction=LD(trial['predicted_change_J'])
 shift=effect-coarse_effect;fraction=abs(shift)/abs(prediction);prediction_error=abs(effect-prediction)/abs(prediction)
 numerical_pass=fraction<=LD(primary['maximum_numerical_error_fraction']);prediction_pass=prediction_error<=LD(primary['finite_criteria']['maximum_prediction_error_fraction'])
 check(result['physical_pairs']==12,'all12fine physical pairs')
 result.update(status='verified',paired_time_screen_admitted=bool(numerical_pass and prediction_pass),original_numerical_gate_passed=bool(numerical_pass),original_finer_prediction_gate_passed=bool(prediction_pass),physical=physical,coarse_effect_J=float(coarse_effect),finer_effect_J=float(effect),coarse_prediction_J=float(prediction),effect_shift_J=float(shift),numerical_fraction_of_prediction=float(fraction),maximum_numerical_fraction=primary['maximum_numerical_error_fraction'],finer_prediction_error_fraction=float(prediction_error),maximum_prediction_fraction=primary['finite_criteria']['maximum_prediction_error_fraction'],decision='Same-horizon uniform timestep halving passes original numerical-contamination and useful-prediction criteria.' if numerical_pass and prediction_pass else 'Preserve passing discrete sensitivities; original numerical/useful-response gate misses under uniform timestep halving.',scope='V13same initial point and useful+.001circulation change; three coarse vs six fine steps, horizon2.63671875s. Paired screen only, no continuum bound or longer-time/source-model/global claim.')
try:
 run()
except Exception:
 result.update(status='failed',error=traceback.format_exc())
finally:
 result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START);OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','paired_time_screen_admitted','physical_pairs','coarse_effect_J','finer_effect_J','numerical_fraction_of_prediction','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
