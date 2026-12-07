"""Independent saved terminal momentum partition under prescribed density."""
import hashlib,importlib,json,platform,sys,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'passage-prescribed-force-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'passage-prescribed-force-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
r=dict(status='running',checks=[],runs=[],comparisons=[],model_calls=0,AD_calls=0,GPU_calls=0,geometry_calls=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):assert ref(i['path'])==i,i['path'];return Path(i['path'])
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():r['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(r,indent=2)+'\n')
def require(name,actual,expected):
 a,b=np.asarray(actual),np.asarray(expected);difference=float(np.max(abs(a-b)));passed=bool(np.allclose(a,b,rtol=1e-10,atol=1e-12));r['checks'].append(dict(name=name,passed=passed,maximum_absolute_difference=difference));assert passed,name
try:
 checked(S['producer']);checked(S['method_source'])
 for item in S['numerical_sources']:checked(item)
 runtime=dict(python=sys.version,executable=sys.executable,numpy=np.__version__,platform=platform.platform(),longdouble_bits=int(np.finfo(LD).bits),longdouble_eps=str(np.finfo(LD).eps));assert runtime==S['runtime'];r['runtime']=runtime
 helper=importlib.import_module('passage_terminal_force_partition')
 p=json.loads(checked(S['parent']).read_text());v=json.loads(checked(S['parent_verification']).read_text());assert p['status']=='measured' and p['stage']=='complete' and v['status']=='verified'
 fields={};saved={}
 for row in p['runs']:
  h=row['horizontal_refinement'];cfg=row['settings'];a=load(row['endpoint']);initial=load(row['initial']);fixed=a['passage_pressure_density_fixed'];assert np.array_equal(fixed,initial['passage_pressure_density_fixed'])
  assert cfg['eq_of_state_type']==1 and cfg['enable_partial_cells'] and not cfg['enable_streamfunction'] and not cfg['coord_degree'];assert not np.any(a['coriolis_t']) and not np.any(a['surface_taux']) and not np.any(a['surface_tauy'])
  tau,previous,older=(int(a[n]) for n in ('tau','taum1','taup1'));face=6*h+1;area=(a['dyt'][2:-2,None]*a['dzt']*a['hfacU'][face,2:-2]).astype(LD)
  pressure_arrays=dict(a,rho=np.broadcast_to(fixed[...,None],a['rho'].shape));history=[]
  for slot,label in ((previous,'last_input'),(older,'preceding_input')):
   hydro=helper.hydrostatic_section(pressure_arrays,slot,face,cfg);adv=helper.advection_section(a,slot,face);raw=a['du'][face,2:-2,:,slot].astype(LD)
   require(f'h{h} {label} raw force',hydro+adv,raw)
   if slot==previous:require(f'h{h} saved du_adv',adv,a['du_adv'][face,2:-2])
   history.append((hydro,adv));saved[f'h{h}-{label}-hydro']=hydro;saved[f'h{h}-{label}-advection']=adv
  require(f'h{h} constant hydro histories',history[0][0],history[1][0])
  ab=LD(str(cfg['AB_eps']));terms=dict(hydrostatic=(LD('1.5')+ab)*history[0][0]-(LD('.5')+ab)*history[1][0],advection=(LD('1.5')+ab)*history[0][1]-(LD('.5')+ab)*history[1][1],mixing=a['du_mix'][face,2:-2].astype(LD),surface_pressure=np.broadcast_to(-(a['psi'][face+1,2:-2,tau].astype(LD)-a['psi'][face,2:-2,tau].astype(LD))[:,None]/LD(a['dxu'][face]),area.shape).copy()*a['maskU'][face,2:-2])
  observed=(a['u'][face,2:-2,:,tau].astype(LD)-a['u'][face,2:-2,:,previous].astype(LD))/LD(str(row['dt_seconds']))
  require(f'h{h} complete momentum increment',sum(terms.values()),observed)
  terms['total']=observed;fields[h]=(terms,area)
  for n,x in terms.items():saved[f'h{h}-{n}']=x
  saved[f'h{h}-area']=area
  r['runs'].append(dict(horizontal_refinement=h,endpoint=row['endpoint'],input_history_slots=[previous,older],output_slot=tau,components={n:helper.component_summary(x,area) for n,x in terms.items()}));save()
 coarse,area=fields[2];fine,af=fields[4];weights=af.reshape(area.shape[0],2,area.shape[1]);require('conservative face areas',weights.sum(1),area)
 deltas={n:np.sum(fine[n].reshape(weights.shape)*weights,axis=1)/np.where(area>0,area,1)-coarse[n] for n in coarse};require('partitioned grid difference',sum(x for n,x in deltas.items() if n!='total'),deltas['total'])
 for n,x in deltas.items():saved['delta-'+n]=x
 for mode in ('full','vertical_shear'):
  values={n:x-helper.depth_mean(x,area) if mode=='vertical_shear' else x for n,x in deltas.items()};norm=np.sum(values['total']**2*area);entries=[]
  for n,x in values.items():
   if n=='total':continue
   entries.append(dict(component=n,weighted_RMS_difference_m_s2=float(np.sqrt(np.sum(x*x*area)/np.sum(area))),signed_projection_fraction=float(np.sum(x*values['total']*area)/norm)))
  require(mode+' projection closure',sum(x['signed_projection_fraction'] for x in entries),1.)
  r['comparisons'].append(dict(mode=mode,total_difference_RMS_m_s2=float(np.sqrt(norm/np.sum(area))),components=entries))
 archive=B/'passage-prescribed-force-v1-fields.npz';assert not archive.exists();np.savez_compressed(archive,**saved);assert archive.stat().st_size<S['budget']['maximum_archive_bytes']
 r.update(status='verified_terminal_force_partition',fields=ref(archive),producer=ref(__file__),specification=ref(SP),parent=S['parent'],method_source=S['method_source'],scope='Independent long-double fixed-density hydrostatic quadrature and occupied C-grid momentum advection over two saved input histories. Full native AB/mixing/surface increment verified before matched-grid signed projections. Final-step force attribution only; no whole-trajectory causal, original spatial gate, continuum or physical/energy adoption.')
except Exception as e:r.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
finally:save()
print(json.dumps({k:r.get(k) for k in ('status','seconds','comparisons','error')}),flush=True)
if r['status']!='verified_terminal_force_partition':raise SystemExit(1)
