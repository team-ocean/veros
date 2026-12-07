"""Independent full-window shear momentum budget from retained velocities."""
import hashlib,importlib,json,platform,sys,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'passage-directional-advection-v2-specification.json';S=json.loads(SP.read_text());OUT=B/'passage-directional-advection-v2.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
r=dict(status='running',checks=0,maximum_errors={},runs=[],comparisons=[],model_calls=0,geometry_calls=0,AD_calls=0,GPU_calls=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):assert ref(i['path'])==i,i['path'];return Path(i['path'])
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def require(name,a,b,rtol=1e-10,atol=1e-12):
 a,b=np.asarray(a),np.asarray(b);error=float(np.max(abs(a-b)));r['checks']+=1;r['maximum_errors'][name]=max(error,r['maximum_errors'].get(name,0));assert np.allclose(a,b,rtol=rtol,atol=atol),name

def reconstruct_w(a,u,v):
 tu=u*a['hfacU'].astype(LD)*a['dzt'].astype(LD);tv=v*a['hfacV'].astype(LD)*a['dzt'].astype(LD)
 divergence=(tu[1:,1:]-tu[:-1,1:])/(a['cost'][None,1:,None].astype(LD)*a['dxt'][1:,None,None].astype(LD))+(a['cosu'][None,1:,None].astype(LD)*tv[1:,1:]-a['cosu'][None,:-1,None].astype(LD)*tv[1:,:-1])/(a['cost'][None,1:,None].astype(LD)*a['dyt'][None,1:,None].astype(LD))
 w=np.zeros_like(u);w[1:,1:]=-np.cumsum(divergence,axis=2,dtype=LD)*a['maskW'][1:,1:];return w

def directional(a,u,v,w,i):
 h=a['dzt'].astype(LD);hu=h*np.where(a['maskU'],a['hfacU'],1).astype(LD);hv=h*np.where(a['maskV'],a['hfacV'],1).astype(LD)
 tu=u*a['maskU']*a['dyt'][None,:,None].astype(LD)*hu;tv=v*a['maskV']*hv*a['cosu'][None,:,None].astype(LD)*a['dxt'][:,None,None].astype(LD);tw=w*a['maskW']*a['area_t'][...,None].astype(LD)
 east=(u[i,2:-2]+u[i+1,2:-2])*(tu[i,2:-2]+tu[i+1,2:-2])/4;west=(u[i-1,2:-2]+u[i,2:-2])*(tu[i-1,2:-2]+tu[i,2:-2])/4
 north=(u[i,2:-2]+u[i,3:-1])*(tv[i+1,2:-2]+tv[i,2:-2])/4;south=(u[i,1:-3]+u[i,2:-2])*(tv[i+1,1:-3]+tv[i,1:-3])/4
 top=np.zeros_like(east);top[:,:-1]=(u[i,2:-2,1:]+u[i,2:-2,:-1])*(tw[i,2:-2,:-1]+tw[i+1,2:-2,:-1])/4;bottom=np.pad(top[:,:-1],((0,0),(1,0)))
 factor=-a['maskU'][i,2:-2].astype(LD)/(hu[i,2:-2]*a['area_u'][i,2:-2,None].astype(LD))
 return dict(zonal=(east-west)*factor,meridional=(north-south)*factor,vertical=(top-bottom)*factor)

def mixing_matrices(a,face,dt):
 wet=a['maskU'][face,2:-2];thickness=a['dzt'].astype(LD)*np.where(wet,a['hfacU'][face,2:-2],1)
 kappa=(a['kappaM'][face,2:-2,:-1].astype(LD)+a['kappaM'][face+1,2:-2,:-1].astype(LD))/2
 conduct=kappa/a['dzw'][:-1].astype(LD)*wet[:,:-1]*wet[:,1:]
 n=wet.shape[1];A=np.broadcast_to(np.eye(n),(wet.shape[0],n,n)).copy();up=np.asarray(dt*conduct/thickness[:,:-1],dtype=float);down=np.asarray(dt*conduct/thickness[:,1:],dtype=float)
 for k in range(n-1):A[:,k,k]+=up[:,k];A[:,k,k+1]-=up[:,k];A[:,k+1,k+1]+=down[:,k];A[:,k+1,k]-=down[:,k]
 return A,wet

def shear(x,area):
 average=np.sum(x*area,axis=1,keepdims=True,dtype=LD)/np.where(area.sum(1,keepdims=True)>0,area.sum(1,keepdims=True),1)
 return (x-average)*(area>0)
def summary(x,area):return float(np.sqrt(np.sum(shear(x,area)**2*area,dtype=LD)/area.sum(dtype=LD)))
def save():r['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(r,indent=2)+'\n')
try:
 checked(S['producer'])
 for item in S['sources']:checked(item)
 runtime=dict(python=sys.version,executable=sys.executable,numpy=np.__version__,platform=platform.platform(),longdouble_bits=int(np.finfo(LD).bits),longdouble_eps=str(np.finfo(LD).eps));assert runtime==S['runtime'];r['runtime']=runtime
 parent=json.loads(checked(S['parent']).read_text());verified=json.loads(checked(S['parent_verification']).read_text());assert parent['status']=='measured' and verified['status']=='verified'
 helper=importlib.import_module('passage_terminal_force_partition');force=load(S['terminal_force_fields']);saved={};results={}
 for row in parent['runs']:
  h=row['horizontal_refinement'];a=load(row['initial']);end=load(row['endpoint']);first=load(row['prescribed_first']);cfg=row['settings'];assert cfg['enable_implicit_vert_friction'] and not any(cfg[n] for n in ('enable_explicit_vert_friction','enable_hor_friction','enable_biharmonic_friction','enable_ray_friction','enable_bottom_friction','enable_quadratic_bottom_friction','enable_TEM_friction','enable_momentum_sources','enable_tke','enable_eke','enable_idemix'))
  assert not np.any(a['coriolis_t']) and not np.any(a['surface_taux']) and not np.any(a['surface_tauy']);assert np.array_equal(first['kappaM'],end['kappaM']) and np.all(first['kappaM']==cfg['kappaM_0'])
  face=6*h+1;area=a['dyt'][2:-2,None].astype(LD)*a['dzt'].astype(LD)*a['hfacU'][face,2:-2].astype(LD);dt=LD(str(row['dt_seconds']));ab=LD(str(cfg['AB_eps']));A,wet=mixing_matrices(dict(a,kappaM=first['kappaM']),face,dt)
  u,v=(a[n][...,int(a['tau'])].astype(LD) for n in ('u','v'));w=reconstruct_w(a,u,v);require('initial W',w,a['w'][...,int(a['tau'])]);previous={n:np.zeros_like(area) for n in ('zonal','meridional','vertical')};cumulative={n:np.zeros_like(area) for n in ('hydrostatic','zonal','meridional','vertical','mixing')};directions=[];mixes=[];increments=[];observed_steps=[];step_summaries=[]
  hydro=force[f'h{h}-hydrostatic'];initial_u=u[face,2:-2].copy();endpoint_observed=None
  # Verify the directional expression against native endpoint tendencies at both input histories.
  for slot in (int(end['taum1']),int(end['taup1'])):
   eu,ev,ew=(end[n][...,slot].astype(LD) for n in ('u','v','w'));require('endpoint history W',reconstruct_w(a,eu,ev),ew);parts=directional(a,eu,ev,ew,face);require('terminal directional sum versus independent total',sum(parts.values()),helper.advection_section(end,slot,face));require('terminal raw force histories',sum(parts.values())+hydro,end['du'][face,2:-2,:,slot])
  with np.load(checked(row['work_velocity_archive']),allow_pickle=False) as z:
   for index in range(192):
    parts=directional(a,u,v,w,face);weighted={n:(LD('1.5')+ab)*x-(LD('.5')+ab)*previous[n] for n,x in parts.items()};hydro_weighted=hydro*((LD('1.5')+ab) if index==0 else 1)
    rhs=np.asarray(u[face,2:-2],dtype=float);solved=np.linalg.solve(A,rhs[...,None])[...,0];require('independent dense friction residual',np.einsum('yij,yj->yi',A,solved),rhs,rtol=1e-12,atol=1e-14);mix=(solved.astype(LD)-u[face,2:-2])/dt*wet
    new_u,new_v=(z[f'{n}-{index:03d}'].astype(LD) for n in ('u','v'));new_w=reconstruct_w(a,new_u,new_v)
    observed=(new_u[face,2:-2]-u[face,2:-2])/dt;total=hydro_weighted+sum(weighted.values())+mix
    require('every-step shear momentum closure',shear(total,area),shear(observed,area));endpoint_observed=new_u[face,2:-2]-initial_u
    if index==0:
     require('first W',new_w,first['w'][...,int(first['tau'])]);require('first mixing',mix,first['du_mix'][face,2:-2])
    if index==191:
     require('terminal W',new_w,end['w'][...,int(end['tau'])]);require('terminal mixing',mix,end['du_mix'][face,2:-2]);require('terminal AB directional total',sum(weighted.values()),force[f'h{h}-advection'])
    cumulative['hydrostatic']+=dt*hydro_weighted;cumulative['mixing']+=dt*mix
    for n in weighted:cumulative[n]+=dt*weighted[n]
    require('cumulative shear momentum closure',shear(sum(cumulative.values()),area),shear(endpoint_observed,area),rtol=1e-10,atol=1e-11)
    directions.append(np.stack([weighted[n] for n in ('zonal','meridional','vertical')]));mixes.append(mix);increments.append(hydro_weighted);observed_steps.append(observed)
    step_summaries.append(dict(step=index+1,cumulative_shear_RMS_m_s={n:summary(x,area) for n,x in cumulative.items()},observed_shear_RMS_m_s=summary(endpoint_observed,area)))
    previous=parts;u,v,w=new_u,new_v,new_w
  results[h]=(cumulative,endpoint_observed,area);saved[f'h{h}-AB-directional']=np.stack(directions);saved[f'h{h}-mixing']=np.stack(mixes);saved[f'h{h}-hydrostatic']=np.stack(increments);saved[f'h{h}-observed-acceleration']=np.stack(observed_steps);saved[f'h{h}-area']=area;saved[f'h{h}-observed-velocity-change']=endpoint_observed
  for n,x in cumulative.items():saved[f'h{h}-cumulative-{n}']=x
  r['runs'].append(dict(horizontal_refinement=h,steps=192,initial=row['initial'],endpoint=row['endpoint'],samples=step_summaries,cumulative_shear_RMS_m_s={n:summary(x,area) for n,x in cumulative.items()},observed_shear_RMS_m_s=summary(endpoint_observed,area)));save()
 c,co,area=results[2];f,fo,farea=results[4];weights=farea.reshape(area.shape[0],2,area.shape[1]);require('matched face areas',weights.sum(1),area)
 def restrict(x):return (x.reshape(weights.shape)*weights).sum(1)/np.where(area>0,area,1)
 deltas={n:restrict(f[n])-c[n] for n in c};observed=restrict(fo)-co;require('complete common-grid cumulative shear closure',shear(sum(deltas.values()),area),shear(observed,area),rtol=1e-10,atol=1e-11)
 target=shear(observed,area);norm=np.sum(target**2*area,dtype=LD);entries=[]
 for n,x in deltas.items():
  x=shear(x,area);entries.append(dict(component=n,vertical_shear_RMS_difference_m_s=summary(x,area),signed_projection_fraction=float(np.sum(x*target*area,dtype=LD)/norm)));saved['delta-cumulative-'+n]=x
 require('cumulative signed projection closure',sum(x['signed_projection_fraction'] for x in entries),1,rtol=1e-8,atol=1e-8)
 r['comparisons'].append(dict(mode='full_window_vertical_shear',total_difference_RMS_m_s=float(np.sqrt(norm/area.sum(dtype=LD))),components=entries));saved['delta-observed-shear']=target
 archive=B/'passage-directional-advection-v2-fields.npz';assert not archive.exists();np.savez_compressed(archive,**saved);assert archive.stat().st_size<=S['budget']['maximum_archive_bytes']
 r.update(status='verified_full_window_directional_shear_budget',fields=ref(archive),producer=ref(__file__),specification=ref(SP),parent=S['parent'],scope='Independent occupied-continuity W, directional finite-volume momentum fluxes, dense column implicit friction and complete shear budgets over all192saved increments per grid. Signed full-window projections use actual trajectories and can cancel; they do not prove a unique causal flux, an operator bug or continuum accuracy. No ocean/AD/GPU calls or original criterion/adoption change.')
except Exception as e:r.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
finally:save()
print(json.dumps({k:r.get(k) for k in ('status','seconds','checks','comparisons','error')}),flush=True)
if r['status']!='verified_full_window_directional_shear_budget':raise SystemExit(1)
