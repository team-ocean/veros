"""Complete native capped circulation tangent against an independent reference."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import ast,copy,hashlib,json,time,traceback,zipfile,subprocess,sys
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from native_midpoint_background_contribution_probe_v7 import install
from native_capped_full_simulation_v4 import simulation
from veros.core import utilities
B=Path(__file__).resolve().parent;SP=B/'native-meridional-energy-prediction-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-meridional-energy-prediction-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,control_AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),operator_evaluations=0,reference_RK45_integrations=0,cases=[])
def ref(p):p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name

def arrays(label,values):
 p=OUT/(label+'.npz');assert not p.exists();np.savez_compressed(p,**{n:np.asarray(v) for n,v in values.items()});return ref(p)
def floating(carry):
 values={n:v for n,v in carry.variables.items() if np.issubdtype(v.dtype,np.floating)}
 for name,fields in carry.diagnostics.items():values.update({'diagnostic_'+name+'_'+n:v for n,v in fields.items() if np.issubdtype(v.dtype,np.floating)})
 return values
report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 checked(SPEC['producer'])
 for item in SPEC['sources']:checked(item)
 from compensated_face_prefix_v2 import continuity
 accepted=json.loads(checked(SPEC['accepted_primal']).read_text());check(accepted['meridional_structural_primal_and_energy_credit_verified'],'genuine meridional structural primal and source credit physically verified');baseline=json.loads(checked(accepted['native']).read_text());baseline_audit=json.loads(checked(accepted['audit']).read_text());s=baseline['settings'];source=json.loads(checked(SPEC['source_specification']).read_text());origin=json.loads(checked(source['native_configuration']).read_text());a=read(origin['cases'][0]['initial']);base=read(source['unperturbed_initial'])
 for item,names in [(source['fixture_helper'],{'fixture','stratification'}),(SPEC['carry_helper'],{'snapshot','restore'}),(SPEC['cn_helper'],{'cn'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 data=fixture(a,base,64,1.,s);initial=dict(temp=data['temp'],salt=data['salt'],u=data['u'],w=data['w'],tke=data['energy'],bank=data['bank'],forcing=data['forcing']);policy=install();model=simulation(initial=initial,dt_seconds=s['dt_mom'])
 with model.state.settings.unlock():model.state.settings.AB_eps=s['AB_eps']
 prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);check(dict(model.state.settings.items())==s,'identical original meridional-case physical settings');current=restore(baseline['initial'],prepared.pack(model.state),baseline['carry_schema']);base_input=read(baseline['initial']);report.update(settings=s,carry_schema=baseline['carry_schema'],baseline_native=accepted['native'],baseline_audit=accepted['audit'],accepted_primal=SPEC['accepted_primal'],provenance=collect(dict(setup='native_meridional_energy_prediction_v1',device='cpu'),source_directory=OUT/'sources'))
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==accepted['provenance'][name],'same runtime '+name)
 seed_raw=json.loads(checked(SPEC['initial_seed_raw']).read_text());saved_seed=read(seed_raw['initial_tangent']);check(len(saved_seed)==164 and saved_seed.keys()==floating(current).keys() and all(np.isfinite(v).all() for v in saved_seed.values()),'complete finite original zonal-control seed');check(all(np.all(v==0) for n,v in saved_seed.items() if n not in ('u','w')),'fixed meridional mode and all non-zonal-control inputs have zero tangent')
 dw=np.zeros_like(saved_seed['w']);ld=np.longdouble
 for slot in range(3):
  prefix=np.cumsum(saved_seed['u'][...,slot].astype(ld)*base_input['dzt'].astype(ld),axis=-1);div=(prefix[1:,1:]-prefix[:-1,1:])/(base_input['dxt'][1:,None,None].astype(ld)*base_input['cost'][None,1:,None].astype(ld));dw[1:,1:,:,slot]=(-div*base_input['maskW'][1:,1:]).astype(float)
 saved_seed['w']=dw;report['initial_seed']=arrays('constructed-input-seed',saved_seed);report['seed_convention']='Original zonal Ucontrol seed. Wtangent independently follows thickness-weighted finite-volume face-prefix divergence in longdouble; first row/column remain fixed exactly as the actual input constructor. No other field or criterion changed.';original_points=json.loads(checked(SPEC['original_points']).read_text());inputs={};points=[]
 for index,point in enumerate(original_points['cases']):
  raw=json.loads(checked(point['native']).read_text());old=read(raw['initial']);check(raw['control']==point['control'] and all(np.array_equal(old[n],base_input[n]) for n in old if n not in ('u','v','w')),'same original signed zonal inputs and thermodynamic fields');u=old['u'];v=base_input['v'];w=base_input['w'].copy()
  for slot in range(3):
   value=continuity(np,u[...,slot],v[...,slot],base_input['dzt'],base_input['dxt'],base_input['dyt'],base_input['cost'],base_input['cosu'],base_input['maskW']);w[1:,1:,:,slot]=value[1:,1:]
  candidate=prepared.replace_variables(current,u=jnp.asarray(u),w=jnp.asarray(w));p,schema=snapshot(OUT/('input-'+str(index)+'.npz'),candidate);value=read(p);check(schema==report['carry_schema'] and len(value)==176 and all(np.array_equal(value[n],base_input[n]) for n in value if n not in ('u','w')),'only original Ucontrol and actual continuity W change; added Vfixed');inputs[(point['epsilon'],point['sign'])]=value;points.append(dict(point,initial=p,index=index))
 seed_ratios={}
 for epsilon in SPEC['FD_scales']:
  plus,minus=inputs[epsilon,1],inputs[epsilon,-1];ratios={}
  for n,direction in saved_seed.items():ratios[n]=float(np.linalg.norm((plus[n]-minus[n])/(2*epsilon)-direction)/(SPEC['criteria']['FD_absolute']+SPEC['criteria']['FD_relative']*np.linalg.norm(direction)))
  seed_ratios[str(epsilon)]=ratios;check(max(ratios.values())<=1,'all164initial seed fields agree with actual 2Dinput differences at original radius')
 report['initial_seed_FD_error_to_tolerance']=seed_ratios
 def controlled(delta):
  variables={n:v+delta*jnp.asarray(saved_seed[n]) for n,v in current.variables.items() if np.issubdtype(v.dtype,np.floating)};candidate=prepared.replace_variables(current,**variables);diagnostics={}
  for name,values in current.diagnostics.items():
   changed=copy.copy(values)
   with changed.unlock():changed.update({field:v+delta*jnp.asarray(saved_seed['diagnostic_'+name+'_'+field]) for field,v in values.items() if np.issubdtype(v.dtype,np.floating)})
   diagnostics[name]=changed
  return candidate._replace(diagnostics=diagnostics)
 before,seed=jax.jvp(controlled,(jnp.asarray(0.),),(jnp.asarray(1.),));report['control_AD_calls']=1;entry=dict(ordinary_native=accepted['native'],ordinary_audit=accepted['audit']);report['jvp']=entry;entry['initial'],schema=snapshot(OUT/'jvp-initial.npz',before);entry['incoming_tangent']=arrays('jvp-input-tangent',floating(seed));incoming=read(entry['initial']);dincoming=read(entry['incoming_tangent']);check(schema==report['carry_schema'] and all(np.array_equal(incoming[n],base_input[n]) for n in incoming) and all(np.array_equal(dincoming[n],saved_seed[n]) for n in saved_seed),'exact176meridional initial and164zonal seed transfer');prepared.install(before,model.state);report.update(stage='native-meridional-JVP',native_evaluations=1,AD_calls=1);save();candidate,tangent=jax.jvp(lambda carry:prepared.step(carry)[0],(before,),(seed,));jax.block_until_ready((candidate,tangent));entry['primal'],schema=snapshot(OUT/'jvp-primal.npz',candidate);entry['carry_tangent']=arrays('jvp-output-tangent',floating(tangent));save();prepared.check_status(candidate);value,fields=read(entry['primal']),read(entry['carry_tangent']);target=read(baseline['endpoint']);check(schema==report['carry_schema'] and len(value)==176 and len(fields)==164 and all(np.isfinite(v).all() for v in fields.values()),'complete finite2Dnative tangent')
 for name,actual in value.items():
  if name=='research_capped_trace':
   original=target[name];active=actual[:,1]>0;check(all(np.array_equal(actual[:,i],original[:,i]) for i in (0,1,3,5)),'same native adaptive time/step/acceptance/status path');check(np.allclose(actual[:,4],original[:,4],rtol=1e-11,atol=1e-16) and np.all(actual[:,4]>=0) and np.all(actual[active,2]>=0) and np.max(actual[active,2])<.9**8,'original moment and adaptive acceptance bounds');entry['normalized_error_estimate_accuracy_claimed']=False;continue
  moment=name in ('tke','tke_diss','research_capped_mean_energy','research_capped_mean_kappa','research_capped_mean_heat','research_capped_minimum_stage_energy');check(np.allclose(actual,target[name],rtol=1e-11 if moment else 1e-12,atol=1e-16 if moment else 1e-11),'original meridional ADprimal accuracy '+name)
 r=(slice(2,-2),slice(2,-2));L=np.longdouble;width=value['dzw'].astype(L).copy();width[-1]/=2;work=L(s['rho_0'])*L(s['dt_mom'])*np.sum(value['kappaM'][r][...,:3].astype(L)*value['research_capped_nmid'][r][...,:3].astype(L)*value['area_t'][r][...,None].astype(L)*width[:3]);check(abs(work-L(baseline_audit['mixing_work_J']))<=L('.01') and np.all(value['tke'][r][...,int(value['tau'])]>=0) and np.all(value['research_background_energy']>=0) and value['research_capped_root_residual']<=1e-13 and value['research_capped_RK_status']==0,'original ADprimal physical stores/root/work');from symmetric_tangent_checks_v2 import verify_stage;entry['stage_checks']=verify_stage(incoming,dincoming,value,fields,s,cn,SPEC['criteria']);report['native_work_derivative_J']=entry['stage_checks']['physical_work_derivative_J'];report['meridional_JVP_staged_physical_checks_verified']=True;save()
 audit_template=json.loads(checked(SPEC['audit_template']).read_text());audit_template.update(producer=SPEC['audit_producer'],primary_specification=ref(SP))
 for point in points:
  label='case-'+str(point['index']);before=restore(point['initial'],prepared.pack(model.state),report['carry_schema']);prepared.install(before,model.state);q=np.asarray(policy['transport_generator'](model.state));report['operator_evaluations']+=1;p=OUT/(label+'-incoming-generator.npz');np.savez_compressed(p,generator=q);report.update(stage='native-'+label,native_evaluations=report['native_evaluations']+1);save();check(report['native_evaluations']<=5,'one JVPplus four missing signed ordinary intervals only');final,_=prepared.step(before);jax.block_until_ready(final);endpoint,schema=snapshot(OUT/(label+'-endpoint.npz'),final);value=read(endpoint);stats={n:float(value['research_capped_'+n]) for n in ('root_residual','RK_status','RK_accepted','RK_rejected','minimum_stage_energy')};raw=dict(status='measured',producer=ref(__file__),specification=ref(SP),case='meridional_structural_v1',control=point['control'],epsilon=point['epsilon'],sign=point['sign'],settings=s,carry_schema=report['carry_schema'],initial=point['initial'],endpoint=endpoint,transport_generator=ref(p),component_statistics=stats,native_evaluations=1,AD_calls=0);cp=OUT/(label+'-report.json');cp.write_text(json.dumps(raw,indent=2)+'\n');row=dict(control=point['control'],epsilon=point['epsilon'],sign=point['sign'],native=ref(cp),initial=point['initial'],endpoint=endpoint);report['cases'].append(row);save();prepared.check_status(final);check(schema==report['carry_schema'] and all(np.isfinite(v).all() for v in value.values()) and stats['root_residual']<=1e-13 and stats['RK_status']==0 and stats['minimum_stage_energy']>=0 and np.all(value['research_background_energy']>=0) and np.all(value['tke'][r][...,int(value['tau'])]>=0),'original signed2Dphysical root/RK/stores');asp=OUT/(label+'-audit-specification.json');asp.write_text(json.dumps(dict(audit_template,native=ref(cp)),indent=2)+'\n');ao=OUT/(label+'-audit');report.update(stage='independent-'+label,reference_RK45_integrations=report['reference_RK45_integrations']+1);save();completed=subprocess.run([sys.executable,checked(SPEC['audit_producer']),str(asp),str(ao)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);(OUT/(label+'-audit.log')).write_text(completed.stdout);audit=json.loads((ao/'result.json').read_text());row.update(audit=ref(ao/'result.json'),audit_specification=ref(asp));save();check(completed.returncode==0 and audit['complete_native_capped_primal_verified'],'independent original signed2Dphysical equations');row['mixing_work_J']=audit['mixing_work_J'];save()
 check(report['native_evaluations']==5 and report['AD_calls']==report['control_AD_calls']==1 and report['operator_evaluations']==report['reference_RK45_integrations']==4,'exact bounded new2Dmodel/AD/seed/audit counts');report.update(status='measured',stage='complete',meridional_directional_and_signed_physical_batch_verified=True,scope='One new complete native2DJVPandfouroriginalzonal signed control intervals,accepted2Dbaseline reused. AddedVfixed; actual Wcontinuity recomputed. Only mathematically unchanged zonal initial-control seed reused and verified against both actual2Dinput radii. Independent source/tracer/funding/root/bank tangent checks and all four physical audits pass. Saved original finite/Taylor/useful judgment remains separate; no reverse/refinement/longer-horizon/inference or adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_evaluations','AD_calls','native_work_derivative_J','meridional_directional_and_signed_physical_batch_verified','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
