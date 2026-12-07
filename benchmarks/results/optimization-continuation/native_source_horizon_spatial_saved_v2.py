"""Reconstruct native fixed-domain spatial response from saved physical arrays."""
from pathlib import Path
import ast,hashlib,json,time,traceback
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'native-source-horizon-spatial-saved-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-source-horizon-spatial-saved-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],native_evaluations=0,AD_calls=0,ODE_integrations=0,cases=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def equal(a,b):return a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a)
try:
 checked(SPEC['producer']);batch=load(SPEC['batch']);primary=load(batch['specification']);check(batch['status']=='measured' and batch['native_evaluations']==5 and batch['operator_evaluations']==batch['reference_RK45_integrations']==5 and batch['AD_calls']==0,'bounded full native spatial batch measured');dimension=load(primary['dimension_change'])
 for pair in dimension['changes']:
  expected=checked(pair['parent']).read_text()
  for item in pair['replacements']:expected=expected.replace(item['original'],item['replacement'])
  check(expected==checked(pair['derived']).read_text(),'frozen dimension-only source changes')
 replay=batch['dimension_replay'];raw=load(replay['accepted']);check(equal(read(replay['initial']),read(raw['initial'])) and equal(read(replay['endpoint']),read(raw['endpoint'])),'independent saved176field64replay parity');source=load(primary['source_specification']);original=load(source['native_configuration']);a0=read(original['cases'][0]['initial']);base=read(source['unperturbed_initial']);p=checked(source['fixture_helper']);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('fixture','stratification')];assert len(nodes)==2;exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals());s=raw['settings'];direct_totals={};audit_totals={}
 for case in batch['cases']:
  row=dict(control=case['control'],grids={});report['cases'].append(row)
  for resolution,nx in [('coarse',64),('fine',128)]:
   entries=case[resolution];check(len(entries)==3,'three original intervals per spatial grid');direct=L(0);audited=L(0);values=[];previous=None
   for number,entry in enumerate(entries,1):
    raw=load(entry['native']);audit=load(entry['audit']);a,b=read(raw['initial']),read(raw['endpoint']);ss=raw['settings'];check(len(a)==len(b)==176 and a.keys()==b.keys() and all(np.isfinite(v).all() for v in b.values()),'complete finite176field spatial checkpoint');check(audit['complete_native_capped_primal_verified'] and ss['nx']==nx and ss['dt_mom']==ss['dt_tracer']==s['dt_mom'] and ss['AB_eps']==(-.5 if number==1 else .1),'same original physical audit,timestep and startup');check(float(a['time'])==(number-1)*s['dt_mom'] and float(b['time'])==number*s['dt_mom'],'common exact physical clocks')
    if previous is not None:check(equal(a,previous),'independent saved176field nonlinear phase connection')
    previous=b;r=(slice(2,-2),slice(2,-2));tau=int(b['tau']);check(np.all(b['tke'][r][...,tau]>=0) and np.all(b['research_background_energy']>=0) and float(b['research_capped_root_residual'])<=1e-13 and float(b['research_capped_RK_status'])==0,'saved original root,RK and strict energy stores');width=b['dzw'].astype(L).copy();width[-1]/=2;work=L(ss['rho_0'])*L(ss['dt_mom'])*np.sum(b['kappaM'][r][...,:3].astype(L)*b['research_capped_nmid'][r][...,:3].astype(L)*b['area_t'][r][...,None].astype(L)*width[:3]);check(abs(work-L(audit['mixing_work_J']))<=L('.01'),'original independent .01Jphysical work criterion from arrays');direct+=work;audited+=L(audit['mixing_work_J']);values.append(dict(interval=number,work_J=float(work),audit_work_J=audit['mixing_work_J'],limited_columns=audit['background_limited_columns'],minimum_fraction=audit['background_factor_minimum'],minimum_background=audit['minimum_physical_background']))
    if number==1:
     fixed=fixture(a0,base,nx,case['control'],ss);t=int(a['tau']);original_fields={'u':fixed['u'],'w':fixed['w'],'temp':fixed['temp'],'salt':fixed['salt'],'tke':fixed['energy']}
     for name,expected in original_fields.items():check(np.array_equal(a[name][r][:,0,:,t],expected) and np.array_equal(a[name][r][:,1,:,t],expected),'same original smooth physical input '+name)
     check(np.array_equal(a['research_background_energy'][r][:,0],fixed['bank']),'same original finite background input')
   row['grids'][resolution]=dict(nx=nx,steps=values,total_work_J=float(direct));direct_totals[case['control'],resolution]=direct;audit_totals[case['control'],resolution]=audited
 effects={n:direct_totals[1.001,n]-direct_totals[1.,n] for n in ('coarse','fine')};recorded={n:audit_totals[1.001,n]-audit_totals[1.,n] for n in ('coarse','fine')};check(all(abs(effects[n]-recorded[n])<=L('.06') and abs(recorded[n]-L(batch[n+'_effect_J']))<=L('1e-8') for n in effects),'physical array response agrees with native independent audits');shift=effects['fine']-effects['coarse'];allowance=L('.12');limit=L(primary['effect_shift_limit_J']);passed=abs(shift)+allowance<=limit;failed=abs(shift)-allowance>limit;check(passed or failed,'saved spatial decision separated from original point precision');check(passed==batch['paired_spatial_screen_passed'],'independent saved spatial decision agrees');coarse=load(SPEC['coarse_failure']);check(coarse['complete_paired_spatial_physical_reconstruction_verified'] and not coarse['paired_spatial_screen_passed'],'original coarse spatial failure retained');observed_order=float(np.log(abs(L(coarse['effect_shift_J'])/shift))/np.log(L(2)));report.update(status='verified',complete_paired_spatial_physical_reconstruction_verified=True,observed_three_grid_effect_order=observed_order,coarse_effect_J=float(effects['coarse']),fine_effect_J=float(effects['fine']),effect_shift_J=float(shift),effect_shift_from_audits_J=batch['effect_shift_J'],original_effect_shift_limit_J=float(limit),point_precision_allowance_J=float(allowance),paired_spatial_screen_passed=bool(passed),scope='Saved complete native64to128three-interval fixed-domain original-control comparison. Every original independent physical audit retained; initial smooth fields unchanged and all176field histories connected exactly. No new integration,derivative,continuum,longer-time,inference or adoption claim. A verified failed paired screen remains failed.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','effect_shift_J','paired_spatial_screen_passed','complete_paired_spatial_physical_reconstruction_verified','error')}))
if report['status']!='verified':raise SystemExit(1)
