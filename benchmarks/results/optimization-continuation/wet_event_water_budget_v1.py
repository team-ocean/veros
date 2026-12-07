"""Independent saved-state water storage and unapplied pressure-only correction."""
import ast,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'wet-event-water-budget-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'wet-event-water-budget-v1.json';assert not OUT.exists();LD=np.longdouble;START=time.perf_counter();r=dict(status='running',checks=0,model_calls=0,geometry_calls=0,AD_calls=0,GPU_calls=0,events=[])
def checked(i):
 p=Path(i['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==i['sha256'];return p
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(c,n):r['checks']+=1;assert bool(c),n
try:
 parent=json.loads(checked(S['parent']).read_text());proof=json.loads(checked(S['verification']).read_text());check(parent['status']=='measured_component_policy' and proof['status']=='verified_component_policy','verified same geometry events')
 source={name:checked(item) for name,item in S['sources'].items()};settings_tree=ast.parse(source['settings'].read_text())
 settings=next(n.value for n in settings_tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SETTINGS' for t in n.targets))
 default={k.value:ast.literal_eval(v.args[0]) for k,v in zip(settings.keys,settings.values) if isinstance(k,ast.Constant) and k.value in ('grav','rho_0')}
 grav,rho=LD(default['grav']),LD(default['rho_0']);check(grav==LD(9.81) and rho==1024,'frozen physical constants')
 check('vs.ssh = vs.psi[..., vs.tau] / settings.grav' in source['pressure'].read_text(),'native pressure-to-height convention')
 fixture=ast.parse(source['fixture'].read_text());assignments=[n for n in ast.walk(fixture) if isinstance(n,ast.Assign)]
 check(any(any(isinstance(t,ast.Attribute) and t.attr=='enable_streamfunction' for t in n.targets) and isinstance(n.value,ast.Constant) and n.value.value is False for n in assignments),'pressure rather than streamfunction fixture')
 check(not any(any(isinstance(t,ast.Attribute) and t.attr in ('grav','rho_0') for t in n.targets) for n in assignments),'fixture retains default gravity/density')
 a=load(parent['initial']);histories=a['psi'].shape[-1];check(histories==3,'three native pressure histories')
 def partition(b):
  roots=np.arange(80)
  def find(i):
   while roots[i]!=i:i=roots[i]
   return i
  for i,j in np.ndindex((8,10)):
   for di,dj,face in ((1,0,b['hu'][i+2,j+2]),(0,1,b['hv'][i+2,j+2])):
    if i+di<8 and j+dj<10 and face>0:roots[find(i*10+j)]=find((i+di)*10+j+dj)
  return np.array([find(i) for i in range(80)]).reshape(8,10)
 def metrics(b,region):
  area=b['area_t'][2:-2,2:-2].astype(LD);wet=b['maskT'][2:-2,2:-2,-1];thickness=b['hfacT'][2:-2,2:-2].astype(LD)*b['dzt'].astype(LD)
  nominal=np.sum(area[...,None]*thickness*region[...,None],dtype=LD);height=b['psi'][2:-2,2:-2].astype(LD)/grav
  free=np.sum(area[...,None]*wet[...,None]*height*region[...,None],axis=(0,1),dtype=LD)
  return area,wet,thickness,nominal,height,free
 for event in parent['events']:
  b=load(event['arrays']);labels=partition(b);wet=b['maskT'][2:-2,2:-2,-1];regions=[labels==v for v in np.unique(labels[wet])];rows=[];total_gain=LD(0)
  for region in regions:
   aa,wa,ha,Va,eta_a,Sa=metrics(a,region);ab,wb,hb,Vb,eta_b,Sb=metrics(b,region)
   check(np.array_equal(a['area_t'],b['area_t']),'same horizontal area');check(abs(Va-np.sum(aa*a['ht'][2:-2,2:-2]*region,dtype=LD))<=500*np.finfo(float).eps*(abs(Va)+1),'independent original depth/volume identity');check(abs(Vb-np.sum(ab*b['ht'][2:-2,2:-2]*region,dtype=LD))<=500*np.finfo(float).eps*(abs(Vb)+1),'independent target depth/volume identity')
   gain=Vb-Va;change=gain+Sb-Sa;A=np.sum(ab*wb*region,dtype=LD);offset=-change/A;corrected=change+A*offset
   check(np.all(abs(corrected)<=500*np.finfo(LD).eps*(abs(gain)+abs(Sa)+abs(Sb)+1)),'algebraic water compensation closes')
   check(np.array_equal(a['psi'][2:-2,2:-2][region],b['psi'][2:-2,2:-2][region]),'stored pressure histories unchanged')
   check(np.all(np.sum(abs(eta_a[region]),dtype=LD)==0) and np.all(np.sum(abs(eta_b[region]),dtype=LD)==0),'zero height at every retained pressure history')
   check(np.sum(abs(a['ssh'][2:-2,2:-2][region]),dtype=LD)==np.sum(abs(b['ssh'][2:-2,2:-2][region]),dtype=LD)==0,'diagnostic SSH also unchanged/zero')
   tracers={}
   for name in ('temp','salt'):
    old=a[name][2:-2,2:-2].astype(LD);new=b[name][2:-2,2:-2].astype(LD)
    nominal0=np.sum(old*(aa[...,None]*ha*region[...,None])[...,None],axis=(0,1,2),dtype=LD);nominal1=np.sum(new*(ab[...,None]*hb*region[...,None])[...,None],axis=(0,1,2),dtype=LD)
    surface0=np.sum(aa[...,None]*wa[...,None]*eta_a*old[:,:,-1,:]*region[...,None],axis=(0,1),dtype=LD)
    surface1=np.sum(ab[...,None]*wb[...,None]*eta_b*new[:,:,-1,:]*region[...,None],axis=(0,1),dtype=LD)
    compensated=np.sum(ab[...,None]*wb[...,None]*(eta_b+offset)*new[:,:,-1,:]*region[...,None],axis=(0,1),dtype=LD)
    delta=nominal1+surface1-nominal0-surface0;counter=nominal1+compensated-nominal0-surface0
    if event['policy']=='components':check(np.all(abs(nominal1-nominal0)<=LD('1e-12')*abs(nominal0)+LD('1e-3')),'previously declared component nominal tracer criterion')
    tracers[name]=dict(nominal_storage_change=[str(v) for v in nominal1-nominal0],surface_aware_storage_change=[str(v) for v in delta],pressure_only_storage_change=[str(v) for v in counter],pressure_only_relative_change=[str(v) for v in counter/np.maximum(abs(nominal0+surface0),1)])
   remote=bool(region[6,0]);total_gain+=gain
   if remote:check(gain==0 and np.all(change==0),'untouched remote water volume')
   check(np.all(gain==change),'no free-surface compensation is hidden in saved data')
   rows.append(dict(remote_basin=remote,nominal_volume_before_m3=str(Va),nominal_volume_after_m3=str(Vb),nominal_volume_gain_m3=str(gain),surface_storage_change_m3=[str(v) for v in Sb-Sa],total_water_storage_change_m3=[str(v) for v in change],reference_mass_change_kg=[str(rho*v) for v in change],target_wet_surface_area_m2=str(A),unapplied_uniform_height_correction_m=[str(v) for v in offset],unapplied_pressure_correction_m2_s2=[str(grav*v) for v in offset],minimum_top_thickness_with_correction_m=[str(v) for v in np.min((hb[:,:,-1,None]+eta_b+offset)[wb&region],axis=0)],tracers=tracers))
  expected=LD(20000)**2*LD(event['depth_m']);check(total_gain==expected,'independent exact opening volume')
  r['events'].append(dict(policy=event['policy'],opening_m=event['depth_m'],global_nominal_volume_gain_m3=str(total_gain),components=rows))
 r.update(status='verified_uncompensated_water',parent=S['parent'],specification=dict(path=str(SP),sha256=hashlib.sha256(SP.read_bytes()).hexdigest()),grav=float(grav),rho_0=float(rho),
   finding='Both75m maps add3e10m3 of nominal water and3.072e13kg of reference mass, with zero compensation in any pressure history or SSH. The component map preserves nominal tracer inventories, not a source-free closed-water event.',
   closed_water_event_admissible=False,pressure_only_correction_adopted=False,
   pressure_only_scope='An unapplied algebraic uniform-height correction closes the linear free-surface water-storage diagnostic, but changes temperature/salinity storage if interpreted using top-cell surface-volume concentrations. This explicitly stated finite-volume interpretation is not an assertion that the native fixed-volume tracer equations already implement that storage.',
   scope='Saved-state geometric and linear free-surface accounting only. Existing domain/component conventions and criteria unchanged. No dynamics, pressure solve, new remap or physical excavation adoption. A common-ocean event needs an explicit water/reservoir and tracer-storage convention before energy/work accounting.')
except Exception as e:r.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
r['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({n:r.get(n) for n in ('status','seconds','finding','error')}),flush=True)
if r['status']!='verified_uncompensated_water':raise SystemExit(1)
