"""Independent product identities for the common-footprint advection remainder."""
import ast,hashlib,json,platform,sys,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'passage-flux-covariance-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'passage-flux-covariance-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
r=dict(status='running',checks=0,maximum_errors={},comparisons=[],model_calls=0,geometry_calls=0,AD_calls=0,GPU_calls=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):assert ref(i['path'])==i,i['path'];return Path(i['path'])
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def require(n,a,b,rtol=1e-10,atol=1e-12):
 a,b=np.asarray(a),np.asarray(b);error=float(np.max(abs(a-b)));r['checks']+=1;r['maximum_errors'][n]=max(error,r['maximum_errors'].get(n,0));assert np.allclose(a,b,rtol=rtol,atol=atol),n

def zonal_identity(cells,mask,dx):
 # Fine-cell squared fluxes on two half-width faces versus one coarse interpolated flux.
 byside=[]
 for start in (0,2):
  a,b,c=cells[start:start+3];m0=(a+b)/2;m1=(b+c)/2;mean=(m0+m1)/2;half=(m1-m0)/2;mu=mean.mean(1);coarse=(a.mean(1)+c.mean(1))/2
  terms=dict(zonal_transverse_variance=((mean-mu[:,None])**2).mean(1),zonal_normal_variance=(half**2).mean(1),zonal_interpolation_curvature=(mu-coarse)*(mu+coarse))
  direct=(m0*m0+m1*m1).mean(1)/2-coarse*coarse;require('zonal squared-flux identity',sum(terms.values()),direct);byside.append(terms)
 return {n:-(byside[1][n]-byside[0][n])/dx*mask for n in byside[0]}

def vertical_identity(cells,wcells,mask,height):
 # Joint normal/transverse average E[a b]-a0 b0 = Cov(a,b)+(Ea-a0)Eb+a0(Eb-b0).
 au=(cells[1:4,...,:-1]+cells[1:4,...,1:])/2;bw=(wcells[:3,...,:-1]+wcells[1:4,...,:-1])/2;weights=np.asarray([.25,.5,.25],dtype=LD)[:,None,None,None]
 ma=(weights*au).sum(0).mean(1);mb=(weights*bw).sum(0).mean(1);a0=((cells[2,...,:-1]+cells[2,...,1:])/2).mean(1);b0=wcells[...,:-1].mean(0).mean(1)
 terms=dict(vertical_covariance=(weights*(au-ma[None,:,None])*(bw-mb[None,:,None])).sum(0).mean(1),vertical_velocity_interpolation=(ma-a0)*mb,vertical_transport_interpolation=a0*(mb-b0))
 direct=(weights*au*bw).sum(0).mean(1)-a0*b0;require('vertical bilinear-flux identity',sum(terms.values()),direct)
 answer={}
 for n,phi in terms.items():
  top=np.pad(phi,((0,0),(0,1)));bottom=np.pad(top[:,:-1],((0,0),(1,0)));answer[n]=-(top-bottom)/height*mask
 return answer

def shear(x,area):
 mean=(x*area).sum(1,keepdims=True)/np.where(area.sum(1,keepdims=True)>0,area.sum(1,keepdims=True),1)
 return (x-mean)*(area>0)
try:
 checked(S['producer'])
 for i in S['sources']:checked(i)
 runtime=dict(python=sys.version,executable=sys.executable,numpy=np.__version__,platform=platform.platform(),longdouble_bits=int(np.finfo(LD).bits),longdouble_eps=str(np.finfo(LD).eps));assert runtime==S['runtime'];r['runtime']=runtime
 source=checked(S['continuity_source']);fn=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='reconstruct_w');namespace=dict(np=np,LD=LD);exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),namespace);reconstruct_w=namespace['reconstruct_w']
 parent=json.loads(checked(S['parent']).read_text());foot=json.loads(checked(S['footprint_report']).read_text());assert foot['status']=='verified_momentum_footprint_split';F=load(foot['fields']);rows=parent['runs'];c=load(rows[0]['initial']);a=load(rows[1]['initial']);area=F['area'];ny,nz=area.shape;mask=area>0;face=25
 require('uniform transverse widths',a['dyt'],np.full_like(a['dyt'],a['dyt'][2]),rtol=0,atol=0);require('coarse transverse double width',c['dyt'][2:-2],2*a['dyt'][2:-2].reshape(ny,2).mean(1),rtol=0,atol=0)
 require('Cartesian U dual area',c['area_u'][13,2:-2],c['dxu'][13]*c['dyt'][2:-2],rtol=0,atol=0);require('Cartesian T area',c['area_t'][13,2:-2],c['area_u'][13,2:-2],rtol=0,atol=0)
 require('normal uniform double width',a['dxu'][face-2:face+3],np.full(5,c['dxu'][13]/2),rtol=0,atol=0)
 for offset in (-2,-1,0,1,2):require('fine Cartesian U area',a['area_u'][face+offset,2:-2],a['dxu'][face+offset]*a['dyt'][2:-2],rtol=0,atol=0)
 for offset in (-1,0,1,2):require('fine Cartesian T area',a['area_t'][face+offset,2:-2],a['dxu'][face]*a['dyt'][2:-2],rtol=0,atol=0)
 fine_mask=np.repeat(mask,2,axis=0)
 for offset in (-2,-1,0,1,2):require('shared fully occupied slab',a['hfacU'][face+offset,2:-2][fine_mask],np.ones(np.count_nonzero(fine_mask)),rtol=0,atol=0)
 height=c['dzt'].astype(LD)*np.where(mask,c['hfacU'][13,2:-2],1).astype(LD);dx=LD(c['dxu'][13]);dt=LD(str(rows[1]['dt_seconds']));ab=LD(str(rows[1]['settings']['AB_eps']))
 names=['zonal_transverse_variance','zonal_normal_variance','zonal_interpolation_curvature','vertical_covariance','vertical_velocity_interpolation','vertical_transport_interpolation'];old={n:np.zeros_like(area) for n in names};cumulative={n:np.zeros_like(area) for n in names};steps=[]
 u,v=(a[n][...,int(a['tau'])].astype(LD) for n in ('u','v'))
 with np.load(checked(rows[1]['work_velocity_archive']),allow_pickle=False) as z:
  for index in range(192):
   w=reconstruct_w(a,u,v);cells=np.stack([u[face+d,2:-2].reshape(ny,2,nz) for d in (-2,-1,0,1,2)]);wcells=np.stack([w[face+d,2:-2].reshape(ny,2,nz) for d in (-1,0,1,2)])
   values=zonal_identity(cells,mask,dx);values.update(vertical_identity(cells,wcells,mask,height));weighted={n:(LD('1.5')+ab)*values[n]-(LD('.5')+ab)*old[n] for n in names}
   require('all-input zonal AB remainder',sum(weighted[n] for n in names if n.startswith('zonal_')),F['AB-common-footprint-remainder'][index,0]);require('all-input vertical AB remainder',sum(weighted[n] for n in names if n.startswith('vertical_')),F['AB-common-footprint-remainder'][index,2])
   for n in names:cumulative[n]+=dt*weighted[n]
   steps.append(np.stack([weighted[n] for n in names]));old=values
   if index<191:u,v=(z[f'{n}-{index:03d}'].astype(LD) for n in ('u','v'))
 for direction in ('zonal','vertical'):require('cumulative '+direction+' identity',sum(cumulative[n] for n in names if n.startswith(direction+'_')),F['common_footprint_remainder-cumulative-'+direction],rtol=1e-10,atol=1e-11)
 observed=F['observed-shear'];common=sum(shear(F['common_footprint_remainder-cumulative-'+n],area) for n in ('zonal','vertical'));same=F['same-field-operator-shear']
 for label,target in [('observed_shear',observed),('same_field_operator_shear',same),('zonal_vertical_common_remainder',common)]:
  norm=np.sum(target*target*area,dtype=LD);entries=[]
  for n,x in cumulative.items():
   y=shear(x,area);entries.append(dict(component=n,vertical_shear_RMS_m_s=float(np.sqrt(np.sum(y*y*area)/area.sum())),signed_projection_fraction=float(np.sum(y*target*area,dtype=LD)/norm)))
  r['comparisons'].append(dict(target=label,components=entries))
  if label=='zonal_vertical_common_remainder':require('identity projection closure',sum(x['signed_projection_fraction'] for x in entries),1,rtol=1e-8,atol=1e-8)
 saved={'AB-components':np.stack(steps),'area':area,'observed-shear':observed,'common-remainder':common}
 for n,x in cumulative.items():saved['cumulative-'+n]=x
 archive=B/'passage-flux-covariance-v1-fields.npz';assert not archive.exists();np.savez_compressed(archive,**saved);assert archive.stat().st_size<=S['budget']['maximum_archive_bytes']
 r.update(status='verified_nonlinear_flux_identities',producer=ref(__file__),specification=ref(SP),fields=ref(archive),steps=192,parent=S['parent'],footprint_report=S['footprint_report'],scope='Independent squared/bilinear product identities on the validated uniform Cartesian shared wet slab. Zonal variance/curvature and vertical covariance/interpolation terms reproduce every archived AB common-footprint zonal/vertical remainder. This confirms the declared algebra on inspected support, not general continuum accuracy, physical adoption or original gate completion; meridional remainder remains excluded from this two-direction identity.')
except Exception as e:r.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
r['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:r.get(k) for k in ('status','seconds','checks','comparisons','error')}),flush=True)
if r['status']!='verified_nonlinear_flux_identities':raise SystemExit(1)
