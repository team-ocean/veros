"""Same-field/states split of full-window prescribed-density advection."""
import ast,hashlib,json,platform,sys,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'passage-advection-operator-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'passage-advection-operator-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
r=dict(status='running',checks=0,maximum_errors={},samples=[],comparisons=[],model_calls=0,geometry_calls=0,AD_calls=0,GPU_calls=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):assert ref(i['path'])==i,i['path'];return Path(i['path'])
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def require(n,a,b,rtol=1e-10,atol=1e-12):
 a,b=np.asarray(a),np.asarray(b);error=float(np.max(abs(a-b)));r['checks']+=1;r['maximum_errors'][n]=max(error,r['maximum_errors'].get(n,0));assert np.allclose(a,b,rtol=rtol,atol=atol),n

def restrict_faces(c,f,u,v):
 nx,ny,nz=c['maskT'].shape;nx-=4;ny-=4
 # Coarse normal faces coincide with odd-indexed fine faces. Average transverse face transports.
 uf=u[1::2];wf=f['dyt'][None,:,None].astype(LD)*f['dzt'].astype(LD)*f['hfacU'][1::2].astype(LD)
 sum_u=(uf*wf).reshape(nx+2,ny+2,2,nz).sum(2,dtype=LD)
 au=c['dyt'][None,1:-1,None].astype(LD)*c['dzt'].astype(LD)*c['hfacU'][1:-1,1:-1].astype(LD)
 require('aligned U face measures',wf.reshape(nx+2,ny+2,2,nz).sum(2,dtype=LD),au,rtol=1e-14)
 vf=v[:,1::2];wf=f['dxt'][:,None,None].astype(LD)*f['dzt'].astype(LD)*f['hfacV'][:,1::2].astype(LD)
 sum_v=(vf*wf).reshape(nx+2,2,ny+2,nz).sum(1,dtype=LD)
 av=c['dxt'][1:-1,None,None].astype(LD)*c['dzt'].astype(LD)*c['hfacV'][1:-1,1:-1].astype(LD)
 require('aligned V face measures',wf.reshape(nx+2,2,ny+2,nz).sum(1,dtype=LD),av,rtol=1e-14)
 ru=np.zeros_like(c['maskU'],dtype=LD);rv=np.zeros_like(c['maskV'],dtype=LD);ru[1:-1,1:-1]=sum_u/np.where(au>0,au,1);rv[1:-1,1:-1]=sum_v/np.where(av>0,av,1)
 return ru,rv

def restrict_w(c,f,w):
 nx,ny,nz=c['maskT'][2:-2,2:-2].shape;fa=f['area_t'][2:-2,2:-2,None].astype(LD);ca=c['area_t'][2:-2,2:-2,None].astype(LD)
 summed=(w[2:-2,2:-2]*fa).reshape(nx,2,ny,2,nz).sum((1,3),dtype=LD)
 return summed/ca

def save():r['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(r,indent=2)+'\n')
try:
 checked(S['producer']);source=checked(S['directional_source']);tree=ast.parse(source.read_text());names={'reconstruct_w','directional','shear'};functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];assert {n.name for n in functions}==names;namespace=dict(np=np,LD=LD);exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),namespace);reconstruct_w,directional,shear=(namespace[n] for n in ('reconstruct_w','directional','shear'))
 runtime=dict(python=sys.version,executable=sys.executable,numpy=np.__version__,platform=platform.platform(),longdouble_bits=int(np.finfo(LD).bits),longdouble_eps=str(np.finfo(LD).eps));assert runtime==S['runtime'];r['runtime']=runtime
 for i in S['sources']:checked(i)
 parent=json.loads(checked(S['parent']).read_text());prior=json.loads(checked(S['directional_report']).read_text());assert prior['status']=='verified_full_window_directional_shear_budget';fields=load(prior['fields']);rows=parent['runs'];assert [x['horizontal_refinement'] for x in rows]==[2,4]
 c,f=(load(x['initial']) for x in rows);nx,ny,nz=c['maskT'][2:-2,2:-2].shape
 for n in ('dzt','zt','zw'):require('common vertical '+n,c[n],f[n],rtol=0,atol=0)
 require('coincident coarse U locations',c['xu'][1:-1],f['xu'][1::2],rtol=1e-14);require('coincident coarse V locations',c['yu'][1:-1],f['yu'][1::2],rtol=1e-14)
 vc=c['area_t'][2:-2,2:-2,None].astype(LD)*c['dzt'].astype(LD)*c['hfacT'][2:-2,2:-2].astype(LD);vf=f['area_t'][2:-2,2:-2,None].astype(LD)*f['dzt'].astype(LD)*f['hfacT'][2:-2,2:-2].astype(LD);require('aligned T occupied volumes',vf.reshape(nx,2,ny,2,nz).sum((1,3),dtype=LD),vc,rtol=1e-14)
 face=13;area=fields['h2-area'];af=fields['h4-area'];weights=af.reshape(ny,2,nz);require('entrance common measures',weights.sum(1),area)
 def section_restrict(x):return (x.reshape(weights.shape)*weights).sum(1,dtype=LD)/np.where(area>0,area,1)
 u,v=(f[n][...,int(f['tau'])].astype(LD) for n in ('u','v'));old={n:np.zeros_like(area) for n in ('zonal','meridional','vertical')};dt=LD(str(rows[0]['dt_seconds']));ab=LD(str(rows[0]['settings']['AB_eps']));accum={kind:{n:np.zeros_like(area) for n in old} for kind in ('same_field_operator','mapped_state')};saved={};operator_steps=[];state_steps=[]
 with np.load(checked(rows[1]['work_velocity_archive']),allow_pickle=False) as z:
  for index in range(192):
   ru,rv=restrict_faces(c,f,u,v);fw=reconstruct_w(f,u,v);rw=reconstruct_w(c,ru,rv);require('restriction commutes with continuity',rw[2:-2,2:-2],restrict_w(c,f,fw))
   mapped=directional(c,ru,rv,rw,face);weighted={n:(LD('1.5')+ab)*mapped[n]-(LD('.5')+ab)*old[n] for n in old};operator={};state={}
   for k,n in enumerate(old):
    fine_AB=section_restrict(fields['h4-AB-directional'][index,k]);coarse_AB=fields['h2-AB-directional'][index,k]
    operator[n]=fine_AB-weighted[n];state[n]=weighted[n]-coarse_AB;require('exact directional split '+n,operator[n]+state[n],fine_AB-coarse_AB)
    accum['same_field_operator'][n]+=dt*operator[n];accum['mapped_state'][n]+=dt*state[n]
   operator_steps.append(np.stack([operator[n] for n in old]));state_steps.append(np.stack([state[n] for n in old]));r['samples'].append(dict(step=index+1,continuity_mapping_verified=True))
   old=mapped
   if index<191:u,v=(z[f'{n}-{index:03d}'].astype(LD) for n in ('u','v'))
 for n in old:require('full-window directional decomposition '+n,shear(accum['same_field_operator'][n]+accum['mapped_state'][n],area),fields['delta-cumulative-'+n],rtol=1e-10,atol=1e-11)
 actual=fields['delta-observed-shear'];adv=sum(fields['delta-cumulative-'+n] for n in old)
 for label,target in [('observed_shear',actual),('advection_shear',adv)]:
  norm=np.sum(target**2*area,dtype=LD);entries=[]
  for kind,bydir in accum.items():
   for n,x in bydir.items():
    y=shear(x,area);entries.append(dict(kind=kind,direction=n,vertical_shear_RMS_difference_m_s=float(np.sqrt(np.sum(y*y*area)/area.sum())),signed_projection_fraction=float(np.sum(y*target*area,dtype=LD)/norm)))
  expected=1 if label=='advection_shear' else sum(x['signed_projection_fraction'] for x in prior['comparisons'][0]['components'] if x['component'] in old)
  require('signed projection closure '+label,sum(x['signed_projection_fraction'] for x in entries),expected,rtol=1e-8,atol=1e-8)
  r['comparisons'].append(dict(target=label,components=entries,grouped_signed_projection_fraction={kind:sum(x['signed_projection_fraction'] for x in entries if x['kind']==kind) for kind in accum}))
 saved['AB-same-field-operator']=np.stack(operator_steps);saved['AB-mapped-state']=np.stack(state_steps);saved['area']=area;saved['observed-shear']=actual;saved['advection-shear']=adv
 for kind,bydir in accum.items():
  for n,x in bydir.items():saved[kind+'-cumulative-'+n]=x
 archive=B/'passage-advection-operator-v1-fields.npz';assert not archive.exists();np.savez_compressed(archive,**saved);assert archive.stat().st_size<=S['budget']['maximum_archive_bytes']
 r.update(status='verified_same_field_momentum_split',fields=ref(archive),producer=ref(__file__),specification=ref(SP),parent=S['parent'],directional_report=S['directional_report'],scope='Conservative staggered normal-face transport mapping with coincident faces, matched T volumes and commuting occupied continuity. Same fine saved velocity field evaluated by fine and coarse advection operators for every AB input; exact operator/state decomposition. Reference-direction dependent projection is not continuum error, a unique causal mechanism or an operator-bug claim. No new ocean/AD/GPU calls or changed original criteria.')
except Exception as e:r.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
finally:save()
print(json.dumps({k:r.get(k) for k in ('status','seconds','checks','comparisons','error')}),flush=True)
if r['status']!='verified_same_field_momentum_split':raise SystemExit(1)
