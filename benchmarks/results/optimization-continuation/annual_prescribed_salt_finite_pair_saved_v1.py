"""Independent finite crossing-pair prediction audit using saved arrays."""
import ast,copy,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'annual-prescribed-salt-finite-pair-saved-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-prescribed-salt-finite-pair-saved-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble;P=(14,6);result=dict(status='running',checks=0,model_calls=0,AD_calls=0,GPU_calls=0,groups=[],local_temperature=[],source_residual=[],primal=[])
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):assert ref(i['path'])==i;return Path(i['path'])
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(c,n):result['checks']+=1;assert bool(c),n
def functions(path,names):
 nodes=[copy.deepcopy(n) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];check(len(nodes)==len(names),'frozen independent functions');exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),globals())
def whiten(v):
 v=np.asarray(v,dtype=LD);out=v.copy()
 for i in range(60):out[i]=(v[i]-np.sum(chol[i,:i]*out[:i],dtype=LD))/chol[i,i]
 return out
try:
 parent=json.loads(checked(S['parent']).read_text());spec=json.loads(checked(parent['specification']).read_text());checked(spec['producer']);pair=json.loads(checked(spec['pair_report']).read_text());proof=json.loads(checked(spec['pair_verification']).read_text());check(parent['status']=='measured' and parent['timestep_JVP_requested']==parent['timestep_JVP_completed']==2,'two measured timestep JVPs');check(proof['status']=='verified' and proof['coupled_pair_passes'],'independent ordinary pair');guard=json.loads(checked(S['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean resource guard');check(parent['policy']['helper']==pair['policy']['helper'],'same source helper');check(ast.dump(ast.parse(checked(parent['policy']['source']).read_text()),include_attributes=False)==ast.dump(ast.parse(checked(pair['policy']['source']).read_text()),include_attributes=False),'same actual forcing kernel');settings=parent['settings'];functions(checked(S['projection_helper']),{'projection','inventory','norm'});functions(checked(S['forcing_helper']),{'forcing'});a0=load(pair['cases'][0]['initial']);a1=load(pair['cases'][1]['initial']);initial=a0;check(len(a0)==172 and a0.keys()==a1.keys(),'complete actual incoming pair');e=LD(str(spec['coordinate']));check(e==LD('-6e-6'),'existing fixed coordinate');direction=load(parent['direction']);base=load(parent['incoming_cast']);floating={n:v for n,v in a0.items() if v.dtype.kind=='f'};check(direction.keys()==floating.keys(),'complete incoming floating direction')
 for n,v in a0.items():
  check(v.dtype==a1[n].dtype and v.shape==a1[n].shape,'same incoming schema '+n);expected=v.astype(np.float64) if v.dtype.kind=='f' else v;check(base[n].dtype==expected.dtype and np.array_equal(base[n],expected),'unaltered rounded baseline '+n)
  if v.dtype.kind=='f':check(np.array_equal(direction[n],((a1[n]-v)/e).astype(np.float64)),'extended subtraction before direction rounding '+n)
  else:check(np.array_equal(v,a1[n]),'fixed nondifferentiable input '+n)
 check(set(parent['active_fields'])=={n for n,v in direction.items() if np.any(v!=0)},'exact active direction fields');p0,p1=(load(c['parameters']) for c in pair['cases']);p=load(parent['baseline_parameters']);pd=load(parent['parameter_direction']);check(p.keys()==pd.keys()==p0.keys()==p1.keys(),'complete parameter schema')
 for n in p:check(np.array_equal(p[n],p0[n].astype(np.float64)) and np.array_equal(pd[n],((p1[n]-p0[n])/e).astype(np.float64)),'exact parameter curve '+n)
 check(not any(np.any(v!=0) for v in pd.values()),'fixed physical parameters for actual pair');check(all(np.array_equal(x,load(spec['GPU_operator'])[n]) for n,x in load(parent['operator']).items()),'exact original GPU pressure operator');chol=load(spec['uncertainty'])['cholesky'][:60,:60].astype(LD);products=load(parent['products']);check(products['baseline'].shape==products['tangent'].shape==(2,64),'complete response products');before=base
 for day,row in enumerate(parent['endpoints'],1):
  b=load(row['primal']);g=load(row['tangent']);b0=load(pair['cases'][0]['steps'][day-1]['endpoint']);b1=load(pair['cases'][1]['steps'][day-1]['endpoint']);check(b.keys()==base.keys() and len(b)==172 and g.keys()==direction.keys(),'complete primal/tangent endpoints')
  for n,v in b.items():
   check(v.shape==base[n].shape and v.dtype==base[n].dtype and np.isfinite(v).all(),'finite native primal schema '+n)
   if n in g:check(g[n].shape==v.shape and g[n].dtype==v.dtype and np.isfinite(g[n]).all(),'finite full tangent '+n)
  check(b['time']-before['time']==settings['dt_tracer'] and b['itt']==before['itt']+1,'native clock');check((int(b['taum1']),int(b['tau']),int(b['taup1']))==(int(before['tau']),int(before['taup1']),int(before['taum1'])),'native history rotation');check(int(b['carry_failure_code'])==0 and int(b['carry_failed_iteration'])==-1,'native status');budget=inventory(before,b,settings);native_obs=projection(b,settings);o0,o1=projection(b0,settings),projection(b1,settings);check(np.allclose(native_obs,products['baseline'][day-1],rtol=1e-10,atol=1e-9),'independent native projection');check(np.allclose(native_obs,o0,rtol=1e-10,atol=1e-9),'existing crossprecision primal budget')
  # With fixed geometry this observer is polynomial of degree at most two in
  # T, S, u, v and B1_gm. Its symmetric unit increment is the exact derivative.
  for n in ('dxt','dyt','dzt','zt','area_t','cosu','xt','yt','xu','yu'):check(np.all(g[n]==0),'fixed observation geometry '+n)
  plus,minus=dict(b),dict(b)
  for n in ('temp','salt','u','v','B1_gm'):plus[n]=b[n].astype(LD)+g[n].astype(LD);minus[n]=b[n].astype(LD)-g[n].astype(LD)
  independent=(projection(plus,settings)-projection(minus,settings))/2;native_tangent=products['tangent'][day-1].astype(LD);check(np.allclose(independent,native_tangent,rtol=1e-10,atol=1e-9),'independent exact polynomial observer differential');target=whiten(native_tangent);secant=whiten((o1-o0)/e);residual=whiten((o1-o0)-e*native_tangent)
  for group in range(5):
   sl=slice(15*group,15*(group+1)) if group<4 else slice(60,64);size=norm(target[sl]);error=norm(secant[sl]-target[sl]);limit=LD('1e-8')+LD('.002')*size;result['groups'].append(dict(day=day,group=group,native_norm=float(size),secant_error=float(error),limit=float(limit),error_over_limit=float(error/limit),passed=bool(error<=limit)))
  actual=b1['temp'][P+(-1,int(b1['tau']))]-b0['temp'][P+(-1,int(b0['tau']))];predicted=e*LD(g['temp'][P+(-1,int(b['tau']))]);error=predicted-actual;result['local_temperature'].append(dict(day=day,actual_change_K=str(actual),predicted_change_K=str(predicted),prediction_error_K=str(error),absolute_error_K=float(abs(error)),relative_error=float(abs(error/actual)) if actual else None,same_sign=bool(predicted*actual>0)))
  source_actual=b1['forc_temp_surface'].astype(LD)-b0['forc_temp_surface'].astype(LD);source_predicted=e*g['forc_temp_surface'].astype(LD);source_error=source_actual-source_predicted;impulse=LD(settings['dt_tracer'])*source_error/b0['dzt'][-1];wet=b0['maskT'][...,-1].copy();wet[:2]=wet[-2:]=False;wet[:,:2]=wet[:,-2:]=False;result['source_residual'].append(dict(day=day,actual_local_heat_flux_change=str(source_actual[P]),predicted_local_heat_flux_change=str(source_predicted[P]),local_unpredicted_source_increment_K=str(impulse[P]),maximum_owned_unpredicted_source_increment_K=float(np.max(abs(impulse[wet])))))
  result['primal'].append(dict(day=day,inventory=budget,maximum_observation_difference=float(np.max(abs(native_obs-o0))),profile_remainder_norm=float(norm(residual[:60]))));before=b
 # At the original cold baseline, cooling is locally zero. A finite move that
 # reaches the warm side can activate the capped heat withdrawal.
 original=forcing(a0);check(a0['temp'][P+(-1,int(a0['tau']))]<LD(-1.8) and original['raw'][P]<0,'actual cold baseline branch');check(LD(result['source_residual'][0]['predicted_local_heat_flux_change'])==0,'zero local baseline cooling derivative');result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=S['parent'],conditional_group_budgets_pass=all(r['passed'] for r in result['groups']),maximum_error_over_group_limit=max(r['error_over_limit'] for r in result['groups']),scope='One fixed actual incoming-pair line at existing-6e-6coordinate, not annualwindgradient or originalcentralFD/Taylor criterion. Independent direction/parameter reconstruction, native172primal and153tangent schemas, physicalobserver differential, originalprimal/sourceinventory budgets and10conditional finiteprediction group checks. LocalTerrors/source residuals diagnostic only, no inventedlocalrelative gate. Four LPordinaryendpoints reused; no model/AD/GPUcalls.')
except Exception as ex:result.update(status='failed',error=f'{type(ex).__name__}: {ex}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result.get(k) for k in ('status','conditional_group_budgets_pass','maximum_error_over_group_limit','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
