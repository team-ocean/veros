"""One/two-step native products for cooling-cap/prescribed-salt physics."""
import ast,copy,hashlib,json,os,time,traceback,zipfile
from pathlib import Path
from importlib import metadata
os.environ.update(JAX_PLATFORMS='cuda,cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='0.45',XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1')
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean,CONTROL_NAMES
from benchmarks.ad_demos.matrix import CASES
from veros.checkpointing import CheckpointedIntegrator,BinomialSchedule
from veros.core.external.solvers.scipy_jax import JAXSciPySolver
from annual_ice_prescribed_salt_policy_v1 import install
B=Path(__file__).resolve().parent;R=B.parents[2];SP=B/'annual-prescribed-salt-year-native-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-prescribed-salt-year-native-v1-gpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',ordinary_steps=0,timestep_JVP_products=0,checkpoint_sweeps=0,control_VJP_products=0,responses=[],reverse=[],snapshot_bytes=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item;return Path(item['path'])
def save():
 report['seconds']=time.perf_counter()-START
 try:report['device_memory']=jax.devices('gpu')[0].memory_stats()
 except Exception:pass
 (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def arrays(name,values):
 p=OUT/(name+'.npz');assert not p.exists()
 with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for key,value in values.items():
   with z.open(key+'.npy','w',force_zip64=True) as f:np.lib.format.write_array(f,np.asarray(value),allow_pickle=False)
 report['snapshot_bytes']+=p.stat().st_size;assert report['snapshot_bytes']<=S['budget']['maximum_snapshot_bytes'];return ref(p)
def payload(carry,floating=False):
 result={n:v for n,v in carry.variables.items() if not floating or np.issubdtype(v.dtype,np.floating)}
 for name,values in carry.diagnostics.items():result.update({'diagnostic_'+name+'_'+n:v for n,v in values.items() if not floating or np.issubdtype(v.dtype,np.floating)})
 if not floating:result.update(carry_failure_code=carry.failure_code,carry_failed_iteration=carry.failed_iteration)
 return result
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def compare(carry,item):
 a=read(item);b={n:np.asarray(v) for n,v in payload(carry).items()};assert a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a),'all172native checkpoint replay'
report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 versions={n:metadata.version(n) for n in ('jax','jaxlib','numpy','scipy')};report['runtime']=dict(versions=versions,device_kinds=[d.device_kind for d in jax.devices('gpu')],cpu_affinity=sorted(os.sched_getaffinity(0)))
 checked(S['policy']);proof=json.loads(checked(S['source_preflight']).read_text());assert proof['status']=='verified_frozen_source' and proof['joint_source_continuity_passes'];parent=json.loads(checked(S['annual_parent']).read_text())
 assert all(versions[n]==parent['provenance']['versions'][n] for n in versions),'same original numerical versions'
 for n,h in parent['provenance']['source_sha256'].items():
  if n.startswith('veros/') or n in ('benchmarks/ad_demos/research_ocean.py','benchmarks/ad_demos/responses.py','benchmarks/ad_demos/finite_response.py'):assert ref(R/n)['sha256']==h,n
 report['policy']=install(OUT);assert report['policy']['helper']==S['policy'];config=dict(parent['config'],artifact_directory=str(OUT),spinup_steps=0);ocean=ResearchOcean(config,CASES['calibration_trajectory']);prepared=ocean.prepared
 with np.load(checked(S['incoming_frame']['arrays']),allow_pickle=False) as archive:
  expected=set(payload(ocean.initial));saved={n[len('baseline_'):]:archive[n] for n in archive.files if n.startswith('baseline_') and not n.startswith('baseline_parameter_')};assert set(saved)==expected and len(expected)==172
  assert all(v.dtype==np.dtype(np.float64) for v in saved.values() if v.dtype.kind=='f')
  values={n:jnp.asarray(saved[n]) for n in ocean.initial.variables.fields()};ocean.initial=prepared.replace_variables(ocean.initial,**values);diagnostics={}
  for name,template in ocean.initial.diagnostics.items():
   d=copy.copy(template)
   with d.unlock():d.update({n:jnp.asarray(saved['diagnostic_'+name+'_'+n]) for n in d.fields()})
   diagnostics[name]=d
  ocean.initial=ocean.initial._replace(diagnostics=diagnostics,failure_code=jnp.asarray(saved['carry_failure_code']),failed_iteration=jnp.asarray(saved['carry_failed_iteration']))
  assert all(np.array_equal(np.asarray(v),saved[n]) for n,v in payload(ocean.initial).items()),'complete original annual incoming carry'
  with np.load(checked(S['original_prepared']),allow_pickle=False) as old:
   for n in ('temp','salt','u','v','dtemp','dsalt','time','itt','tau','taum1','taup1','dzt','area_t','qnet','qnec','sst_clim','sss_clim'):assert np.array_equal(saved[n],old[n]),'original frozen preparation '+n
  assert float(ocean.initial.variables.time)==parent['prepared_time_seconds'] and int(ocean.initial.variables.itt)==360
 report['incoming_cast']=arrays('incoming-native-float64',payload(ocean.initial))
 state=prepared._make_state(ocean.initial.variables);solver=JAXSciPySolver(state);jax.block_until_ready(solver._coefficients);diags,offsets,mask,scale=solver._coefficients;actual=dict(offsets=np.asarray(offsets,dtype=np.int32),boundary_mask=np.asarray(mask),rhs_scale=np.asarray(scale),**{'diagonal_'+str(i):np.asarray(v) for i,v in enumerate(diags)})
 with np.load(checked(S['GPU_operator']),allow_pickle=False) as old:assert actual.keys()==set(old.files) and all(np.array_equal(v,old[n]) for n,v in actual.items()),'exactoriginal GPUA64operator'
 prepared._template._linear_solver=solver;ocean.sim.state._linear_solver=solver;report['operator']=arrays('exact-native-pressure-operator',actual)
 report['settings']=dict(ocean.sim.state.settings.items());report['config']=config;report['control_names']=[CONTROL_NAMES[i] for i in S['control_indices']];report['wind_pattern']=arrays('wind-pattern',dict(values=ocean.wind))
 def controlled(z):return ocean.controls(jnp.zeros(len(CONTROL_NAMES)).at[jnp.asarray(S['control_indices'])].set(z))
 point=jnp.zeros(3);start,parameters=controlled(point);report['baseline_initial']=arrays('controlled-baseline-initial',payload(start));parameter_base={n:np.asarray(v) for n,v in parameters.items()}
 for n,v in parameters.items():parameter_base[n]=np.asarray(v)
 report['baseline_parameters']=arrays('controlled-baseline-parameters',parameter_base)
 # All inputs for the independent ordinary differences are saved before stepping.
 local=json.loads(checked(S['local_admission']).read_text());assert local['status']=='verified' and local['conditional_group_budgets']['passed']==10;report['local_admission']=S['local_admission'];report['FD_inputs']=[]
 for ci in range(3):
  for epsilon in S['FD_scales']:
   for sign in (1,-1):
    z=np.eye(3)[ci]*epsilon*sign;c,p=controlled(jnp.asarray(z));report['FD_inputs'].append(dict(control=ci,control_name=report['control_names'][ci],epsilon=epsilon,sign=sign,controls=z.tolist(),initial=arrays(f'FD-initial-{ci}-{epsilon}-{sign}',payload(c)),parameters=arrays(f'FD-parameters-{ci}-{epsilon}-{sign}',p)))
 report['uncertainty']=S['uncertainty'];uncertainty=read(S['uncertainty']);chol=uncertainty['cholesky'];assert chol.shape==(180,180);report['covariance']=arrays('fixed-covariance',dict(cholesky=chol))
 from benchmarks.ad_demos.responses import Response
 response=Response(ocean,jnp.asarray(S['control_indices']),config);provider=response.finite_provider();assert provider.specifications()==[(0,0,(120,240,360))]
 for n,v in read(report['baseline_initial']).items():assert np.array_equal(np.asarray(payload(provider.controls(point,0,0)[0])[n]),v),'same original response preparation '+n
 report.update(stage='annual_forward_and_three_columns',ordinary_steps=0,linearization_primal_steps=0,timestep_JVP_products=0,checkpoints=[],tangent_boundaries=[],daily_checks=[],snapshot_scope='Full172states at0/1/119/120/239/240/359/360; all153floatingcolumns at120/240/360; daily source frames/Nsqr/predicates/observations. All360nativeinventory checks are runtime monitors, independently recomputable atfour fullstate transitions.')
 LD=np.longdouble;helpers={}
 def check(condition,label):assert bool(condition),label
 helper=checked(S['inventory_helper']);nodes=[copy.deepcopy(n) for n in ast.parse(helper.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='inventory'];assert len(nodes)==1;scope=dict(np=np,LD=LD,check=check);exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(helper),'exec'),scope);inventory=scope['inventory']
 fixed={n:np.asarray(v) for n,v in start.variables.items() if n in ('area_t','dzt','maskT','maskW','qnet','qnec','sst_clim','sss_clim')};eps=np.finfo(float).eps;wet=fixed['maskT'][...,-1].copy();owned=wet.copy();owned[:2]=owned[-2:]=False;owned[:,:2]=owned[:,-2:]=False;convection_owned=fixed['maskW'].copy();convection_owned[:2]=convection_owned[-2:]=False;convection_owned[:,:2]=convection_owned[:,-2:]=False;convection_owned[...,-1]=False
 # Tags follow the public tangent codec's PyTree order, including diagnostics.
 tags=copy.copy(start.variables)
 for n in tags.fields():object.__setattr__(tags,n,n)
 ds={}
 for name,d in start.diagnostics.items():
  t=copy.copy(d)
  for n in t.fields():object.__setattr__(t,n,'diagnostic_'+name+'_'+n)
  ds[name]=t
 tagged=start._replace(variables=tags,diagnostics=ds,failure_code='carry_failure_code',failed_iteration='carry_failed_iteration');float_names=[name for name,value in zip(jax.tree.leaves(tagged),jax.tree.leaves(start),strict=True) if np.issubdtype(value.dtype,np.floating)];assert len(float_names)==153
 journal=OUT/'daily-journal.jsonl';assert not journal.exists();native_step=prepared.step;attached=False;native_observe=None
 def source_record(before,after,count):
  t0=int(before.variables.tau);T=np.asarray(before.variables.temp)[...,-1,t0];salt=np.asarray(before.variables.salt)[...,-1,t0];clock=float(before.variables.time);phase=clock%(360*86400.);month=int(phase//(30*86400.));following=(month+1)%12;w=(phase-month*30*86400.)/(30*86400.);clim={n:(1-w)*fixed[n][...,month]+w*fixed[n][...,following] for n in ('qnet','qnec','sst_clim','sss_clim')};raw=(clim['qnet']+clim['qnec']*(clim['sst_clim']-T))*wet/3991.86795711963/float(settings['rho_0']);dt=float(settings['dt_tracer']);h=fixed['dzt'][-1];stock=np.maximum(T-(-1.8),0)*h/dt;heat=np.where(raw<0,-np.minimum(stock,np.maximum(-raw,0)),raw);Sraw=(1./(30*86400.))*(clim['sss_clim']-salt)*wet*h;actualheat=np.asarray(after.variables.forc_temp_surface);actualsalt=np.asarray(after.variables.forc_salt_surface);heat_scale=(abs(clim['qnet'])+abs(clim['qnec'])*(abs(clim['sst_clim'])+abs(T)))/3991.86795711963/float(settings['rho_0'])+(abs(T)+1.8)*h/dt;salt_scale=(abs(clim['sss_clim'])+abs(salt))*h/(30*86400.);hb=128*eps*(heat_scale+np.finfo(float).tiny);sb=128*eps*(salt_scale+np.finfo(float).tiny);check(np.all(abs(actualheat-heat)<=hb),'native source heat backward-scaled bound');check(np.all(abs(actualsalt-Sraw)<=sb),'native prescribed salt source bound');check(np.all(dt*actualheat/h>=-np.maximum(T-(-1.8),0)-128*eps*(abs(T)+1.8+1)),'isolated cooling stock')
  nsqr=np.asarray(before.variables.Nsqr)[...,t0];cool=(raw<0)&owned;limited=(raw<0)&(stock<-raw)&owned;empty=(T<=-1.8)&cool;oldice=(T*wet< -1.8)&cool;eligible=(T>=-1.8)&owned;convection=(nsqr<0)&convection_owned
  return arrays('source-'+str(count),dict(temperature_before=T,salinity_before=salt,time_before=np.asarray(before.variables.time),iteration_before=np.asarray(before.variables.itt),Nsqr_before=nsqr,heat_flux=actualheat,salt_flux=actualsalt,cooling=np.packbits(cool),capacity_limited=np.packbits(limited),empty_capacity=np.packbits(empty),old_ice=np.packbits(oldice),eligible=np.packbits(eligible),convection=np.packbits(convection))),dict(cooling_cells=int(cool.sum()),capacity_limited_cells=int(limited.sum()),empty_capacity_cells=int(empty.sum()),old_ice_cells=int(oldice.sum()),maximum_heat_source_error_fraction=float(np.max(abs(actualheat-heat)/np.maximum(hb,np.finfo(float).tiny))),maximum_salt_source_error_fraction=float(np.max(abs(actualsalt-Sraw)/np.maximum(sb,np.finfo(float).tiny))))
 settings=report['settings']
 def recorded_step(carry,*,parameters=None,step_inputs=None):
  if any(isinstance(x,jax.core.Tracer) for x in jax.tree.leaves((carry,parameters))):return native_step(carry,parameters=parameters,step_inputs=step_inputs)
  result=native_step(carry,parameters=parameters,step_inputs=step_inputs);jax.block_until_ready(result);after=result[0];prepared.check_status(after);count=report['ordinary_steps']+1;assert count<=360;before={n:np.asarray(getattr(carry.variables,n)) for n in ('temp','salt','dtemp','dsalt','tau','taum1','taup1')};before.update({n:fixed[n] for n in ('area_t','dzt','maskT')});out=payload(after)
  for n,v in out.items():v=np.asarray(v);check(v.shape==saved[n].shape and v.dtype==saved[n].dtype and np.isfinite(v).all(),'finite full annual schema '+n)
  check(int(after.variables.itt)==int(start.variables.itt)+count and float(after.variables.time)==float(start.variables.time)+count*float(settings['dt_tracer']),'original annual clock');check((int(after.variables.taum1),int(after.variables.tau),int(after.variables.taup1))==(int(carry.variables.tau),int(carry.variables.taup1),int(carry.variables.taum1)),'annual history rotation');positive=np.asarray(after.variables.salt)[...,int(after.variables.tau)][fixed['maskT']];check(np.all(positive>0),'positive wet annual salinity');budget=inventory(before,{n:np.asarray(v) for n,v in after.variables.items()},settings);source_ref,source_checks=source_record(carry,after,count);observations=np.asarray(ocean.observe(after));check(np.isfinite(observations).all(),'finite daily observations');row=dict(day=count,source=source_ref,inventory=budget,source_checks=source_checks,observations=observations.tolist(),minimum_wet_salinity=float(np.min(positive)))
  if count in (1,119,120,239,240,359,360):
   checkpoint=arrays('checkpoint-'+str(count),out);report['checkpoints'].append(dict(day=count,arrays=checkpoint));row['checkpoint']=checkpoint
  with journal.open('a') as f:f.write(json.dumps(row)+'\n')
  report['ordinary_steps']=count;report['linearization_primal_steps']=count;report['timestep_JVP_products']=3*count;report['last_day']=count;report['daily_checks'].append(dict(day=count,source_checks=source_checks,minimum_wet_salinity=row['minimum_wet_salinity']));
  global attached,native_observe
  if not attached:
   native_observe=provider.matrix_observe
   def capture(c,columns):
    values=native_observe(c,columns);jax.block_until_ready((values,columns));assert len(columns)==len(float_names);check(all(np.isfinite(np.asarray(v)).all() for v in columns),'finite complete annual tangent columns');day=report['ordinary_steps'];assert day in (120,240,360);tref=arrays('control-columns-'+str(day),dict(zip(float_names,columns,strict=True)));report['tangent_boundaries'].append(dict(day=day,columns=tref));save();return values
   provider.matrix_observe=capture;attached=True
  if count==1 or count%10==0:save()
  return result
 prepared.step=recorded_step;save();began=time.perf_counter();values,columns=provider.jacobian(point);jax.block_until_ready((values,columns));prepared.step=native_step;report['annual_matrix_seconds']=time.perf_counter()-began;values,columns=np.asarray(values),np.asarray(columns);assert values.shape==(3,64) and columns.shape==(3,3,64) and np.isfinite(values).all() and np.isfinite(columns).all();report['products']=arrays('annual-linearization',dict(values=values,columns=columns,jacobian=columns.transpose(1,2,0),cholesky=chol));report['journal']=ref(journal);assert report['ordinary_steps']==360 and report['timestep_JVP_products']==1080 and report['linearization_primal_steps']==360 and len(report['tangent_boundaries'])==3;report['maximum_timestep_or_product_evaluations']=1800;report.update(status='measured_native_annual',stage='native_annual_complete',decision='Native changed-source annual baseline and all three forward columns measured at original120/240/360 windows from original frozen annual preparation. Daily native source/primal/physical monitors retained. Independent saved projection/source/checkpoint audit and extended ordinary differences/Taylor/reverse remain required. No fitting or original annual gate clearance.')
except Exception as ex:report.update(status='failed',error=f'{type(ex).__name__}: {ex}',traceback=traceback.format_exc())
finally:
 jax.effects_barrier();save()
print(json.dumps({k:report.get(k) for k in ('status','stage','seconds','ordinary_steps','timestep_JVP_products','error')}),flush=True)
if report['status']!='measured_native_annual':raise SystemExit(1)
