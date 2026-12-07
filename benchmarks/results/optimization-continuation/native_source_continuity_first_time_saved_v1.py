"""Saved-array cumulative physical-work reconstruction for paired timesteps."""
from pathlib import Path
import json,hashlib,time,traceback
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'native-source-continuity-first-time-saved-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-source-continuity-first-time-saved-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],cases=[],native_evaluations=0,AD_calls=0,reference_ODE_integrations=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
try:
 checked(SPEC['producer']);batch=load(SPEC['batch']);check(batch['status']=='measured' and batch['native_evaluations']==5 and batch['operator_evaluations']==5 and batch['AD_calls']==0,'complete bounded physical timestep batch');totals={};r=(slice(2,-2),slice(2,-2));minimum_factors=[]
 for case in batch['cases']:
  for resolution in ('coarse','fine'):
   total=L(0);previous=None;rows=case[resolution];check(len(rows)==(1 if resolution=='coarse' else 2),'complete one versus two interval horizon');summary=[]
   for row in rows:
    raw=load(row['native']);audit=load(row['audit']);check(audit['complete_native_capped_primal_verified'],'independent original physical audit retained');a=read(raw['initial']);b=read(raw['endpoint']);s=raw['settings'];check(len(a)==len(b)==176,'complete176field captures')
    if previous is not None:check(a.keys()==previous.keys() and all(np.array_equal(a[n],previous[n]) for n in a),'exact176field complete time/history chain')
    check(float(b['time'])-float(a['time'])==s['dt_mom'],'exact physical step clock');width=a['dzw'].astype(L).copy();width[-1]/=2;work=L(s['rho_0'])*L(s['dt_mom'])*np.sum(b['kappaM'][r][...,:3].astype(L)*b['research_capped_nmid'][r][...,:3].astype(L)*a['area_t'][r][...,None].astype(L)*width[:3]);check(abs(work-L(audit['mixing_work_J']))<=L('.01'),'original .01Jpoint work from saved arrays');total+=work;minimum=float(np.min(b['research_background_factor'][r]));summary.append(dict(time_seconds=float(b['time']),physical_work_J=float(work),minimum_funding_fraction=minimum,limited_columns=int(np.sum(b['research_background_factor'][r]<1)),minimum_physical_background=float(np.min(b['research_background_energy'][r][...,:3]))));minimum_factors.append(minimum);previous=b
   check(float(previous['time'])==SPEC['horizon_seconds'],'same exact physical horizon');totals[(case['control'],resolution)]=total;report['cases'].append(dict(control=case['control'],resolution=resolution,cumulative_work_J=float(total),intervals=summary))
 effects={resolution:totals[(1.001,resolution)]-totals[(1.,resolution)] for resolution in ('coarse','fine')};shift=effects['fine']-effects['coarse'];limit=L(str(SPEC['effect_shift_limit_J']));point_bound=L('.01')*6;check(abs(effects['coarse']-L(batch['coarse_effect_J']))<=L('.01'),'matched changed coarse useful physical effect');passed=abs(shift)<=limit;separated=abs(abs(shift)-limit)>point_bound;report.update(coarse_effect_J=float(effects['coarse']),fine_effect_J=float(effects['fine']),effect_shift_J=float(shift),original_effect_shift_limit_J=float(limit),conservative_sum_point_work_budget_J=float(point_bound),decision_separated_from_sum_point_precision=bool(separated),paired_time_screen_passed=bool(passed),minimum_funding_fraction=float(min(minimum_factors)));check(separated,'decision separated from conservative sum of original point-work budgets');check(bool(batch['paired_time_screen_passed'])==bool(passed) and abs(L(batch['effect_shift_J'])-shift)<=point_bound,'producer decision and saved-array reconstruction agree');report.update(status='verified',complete_paired_time_physical_reconstruction_verified=True,scope='Independent saved-array work reconstruction and exact176field histories for changed probe7coarse1interval and fine2intervals at original controls/Hhorizon. Original independent physical audits retained. Original frozen effect budget unchanged. All earlier source/time/continuity failures remain failed and older discrete forward/reverse/finite evidence stays in its original scope. Changed-map derivative and three-interval accuracy remain open. No continuum, spatial, longer-horizon or adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','complete_paired_time_physical_reconstruction_verified','effect_shift_J','paired_time_screen_passed','error')}))
if report['status']!='verified':raise SystemExit(1)
