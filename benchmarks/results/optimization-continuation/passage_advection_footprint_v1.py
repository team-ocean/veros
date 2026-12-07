"""Match normal dual-volume footprints in retained momentum advection."""
import ast,hashlib,json,platform,sys,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'passage-advection-footprint-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'passage-advection-footprint-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
r=dict(status='running',checks=0,maximum_errors={},comparisons=[],model_calls=0,geometry_calls=0,AD_calls=0,GPU_calls=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):assert ref(i['path'])==i,i['path'];return Path(i['path'])
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def require(n,a,b,rtol=1e-10,atol=1e-12):
 a,b=np.asarray(a),np.asarray(b);error=float(np.max(abs(a-b)));r['checks']+=1;r['maximum_errors'][n]=max(error,r['maximum_errors'].get(n,0));assert np.allclose(a,b,rtol=rtol,atol=atol),n
try:
 checked(S['producer']);src=checked(S['directional_source']);tree=ast.parse(src.read_text());names={'reconstruct_w','directional','shear'};functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];assert {n.name for n in functions}==names;namespace=dict(np=np,LD=LD);exec(compile(ast.Module(body=functions,type_ignores=[]),str(src),'exec'),namespace);reconstruct_w,directional,shear=(namespace[n] for n in ('reconstruct_w','directional','shear'))
 runtime=dict(python=sys.version,executable=sys.executable,numpy=np.__version__,platform=platform.platform(),longdouble_bits=int(np.finfo(LD).bits),longdouble_eps=str(np.finfo(LD).eps));assert runtime==S['runtime'];r['runtime']=runtime
 parent=json.loads(checked(S['parent']).read_text());operator=json.loads(checked(S['operator_report']).read_text());prior=json.loads(checked(S['directional_report']).read_text());assert operator['status']=='verified_same_field_momentum_split' and prior['status']=='verified_full_window_directional_shear_budget';O=load(operator['fields']);F=load(prior['fields']);rows=parent['runs'];c=load(rows[0]['initial']);a=load(rows[1]['initial']);face=25;area=F['h2-area'];fa=F['h4-area'];ny,nz=area.shape;weights=fa.reshape(ny,2,nz)
 # Exact overlap lengths of the coarse dual interval with three fine dual intervals.
 center=LD(c['xu'][13]);width=LD(c['dxu'][13]);left,right=center-width/2,center+width/2;overlap=[]
 for i in (face-1,face,face+1):
  x=LD(a['xu'][i]);dx=LD(a['dxu'][i]);overlap.append(max(LD(0),min(right,x+dx/2)-max(left,x-dx/2))/width)
 require('normal dual overlap weights',overlap,np.asarray([.25,.5,.25],dtype=LD),rtol=0,atol=1e-14)
 for i in (face-1,face,face+1):require('shared wet vertical slab',a['hfacU'][i,2:-2][fa>0],a['hfacU'][face,2:-2][fa>0],rtol=0,atol=0)
 def restrict(x):return (x.reshape(weights.shape)*weights).sum(1,dtype=LD)/np.where(area>0,area,1)
 u,v=(a[n][...,int(a['tau'])].astype(LD) for n in ('u','v'));old={n:np.zeros_like(fa) for n in ('zonal','meridional','vertical')};ab=LD(str(rows[1]['settings']['AB_eps']));dt=LD(str(rows[1]['dt_seconds']));accum={kind:{n:np.zeros_like(area) for n in old} for kind in ('normal_footprint','common_footprint_remainder')};foot_steps=[];remainder_steps=[]
 with np.load(checked(rows[1]['work_velocity_archive']),allow_pickle=False) as z:
  for index in range(192):
   w=reconstruct_w(a,u,v);parts=[directional(a,u,v,w,i) for i in (face-1,face,face+1)];wide={n:sum(weight*p[n] for weight,p in zip(overlap,parts)) for n in old};weighted={n:(LD('1.5')+ab)*wide[n]-(LD('.5')+ab)*old[n] for n in old};foot={};rem={}
   for k,n in enumerate(old):
    center=F['h4-AB-directional'][index,k];foot[n]=restrict(center-weighted[n]);rem[n]=O['AB-same-field-operator'][index,k]-foot[n];require('exact footprint split '+n,foot[n]+rem[n],O['AB-same-field-operator'][index,k]);accum['normal_footprint'][n]+=dt*foot[n];accum['common_footprint_remainder'][n]+=dt*rem[n]
   foot_steps.append(np.stack([foot[n] for n in old]));remainder_steps.append(np.stack([rem[n] for n in old]));old=wide
   if index<191:u,v=(z[f'{n}-{index:03d}'].astype(LD) for n in ('u','v'))
 for n in old:require('full-window operator footprint closure '+n,shear(accum['normal_footprint'][n]+accum['common_footprint_remainder'][n],area),shear(O['same_field_operator-cumulative-'+n],area),rtol=1e-10,atol=1e-11)
 actual=O['observed-shear'];same=sum(shear(O['same_field_operator-cumulative-'+n],area) for n in old)
 for label,target in [('observed_shear',actual),('same_field_operator_shear',same)]:
  norm=np.sum(target**2*area,dtype=LD);entries=[]
  for kind,bydir in accum.items():
   for n,x in bydir.items():
    y=shear(x,area);entries.append(dict(kind=kind,direction=n,vertical_shear_RMS_difference_m_s=float(np.sqrt(np.sum(y*y*area)/area.sum())),signed_projection_fraction=float(np.sum(y*target*area,dtype=LD)/norm)))
  r['comparisons'].append(dict(target=label,components=entries,grouped_signed_projection_fraction={kind:sum(x['signed_projection_fraction'] for x in entries if x['kind']==kind) for kind in accum}))
  expected=1 if label=='same_field_operator_shear' else next(x for x in operator['comparisons'] if x['target']=='observed_shear')['grouped_signed_projection_fraction']['same_field_operator'];require('grouped footprint projection closure '+label,sum(x['signed_projection_fraction'] for x in entries),expected,rtol=1e-8,atol=1e-8)
 saved={'AB-normal-footprint':np.stack(foot_steps),'AB-common-footprint-remainder':np.stack(remainder_steps),'area':area,'observed-shear':actual,'same-field-operator-shear':same}
 for kind,bydir in accum.items():
  for n,x in bydir.items():saved[kind+'-cumulative-'+n]=x
 archive=B/'passage-advection-footprint-v1-fields.npz';assert not archive.exists();np.savez_compressed(archive,**saved);assert archive.stat().st_size<=S['budget']['maximum_archive_bytes']
 r.update(status='verified_momentum_footprint_split',fields=ref(archive),producer=ref(__file__),specification=ref(SP),parent=S['parent'],operator_report=S['operator_report'],normal_overlap_weights=[float(x) for x in overlap],scope='Saved fine momentum acceleration interpreted on matching coarse normal dual-volume footprint using exact overlap1/4,1/2,1/4on the common wet slab, plus transverse conservative restriction. Full-window split of same-field operator discrepancy; reference-dependent nonorthogonal signed projection, not a proof of consistency, a bug, or continuum accuracy. No new ocean/AD/GPU calls or original gate change.')
except Exception as e:r.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
r['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:r.get(k) for k in ('status','seconds','checks','comparisons','error')}),flush=True)
if r['status']!='verified_momentum_footprint_split':raise SystemExit(1)
