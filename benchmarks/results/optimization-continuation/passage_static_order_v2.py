"""Test a spatial-error model on one retained fine velocity trajectory."""
import ast,hashlib,json,platform,sys,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'passage-static-order-v2-specification.json';S=json.loads(SP.read_text());OUT=B/'passage-static-order-v2.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
r=dict(status='running',checks=0,maximum_errors={},samples=[],comparisons=[],model_calls=0,geometry_calls=0,AD_calls=0,GPU_calls=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):assert ref(i['path'])==i,i['path'];return Path(i['path'])
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def require(n,a,b,rtol=1e-10,atol=1e-12):
 a,b=np.asarray(a,dtype=LD),np.asarray(b,dtype=LD);err=float(np.max(abs(a-b)));r['checks']+=1;r['maximum_errors'][n]=max(err,r['maximum_errors'].get(n,0));assert np.allclose(a,b,rtol=rtol,atol=atol),n

def geometry(f,q):
 fx,fy,nz=f['maskT'][2:-2,2:-2].shape;nx,ny=fx//q,fy//q;dx=LD(f['dxt'][2])*q;dy=LD(f['dyt'][2])*q;h=np.zeros((nx+4,ny+4,nz),dtype=LD);blocks=f['hfacT'][2:-2,2:-2].astype(LD).reshape(nx,q,ny,q,nz);inside=blocks.mean((1,3));require('aligned topology blocks q'+str(q),blocks,np.broadcast_to(inside[:,None,:,None],blocks.shape),rtol=0,atol=0);h[2:-2,2:-2]=inside;hu=h.copy();hv=h.copy();hu[:-1]=np.minimum(h[:-1],h[1:]);hv[:,:-1]=np.minimum(h[:,:-1],h[:,1:]);mask=h>0;mw=mask.copy();mw[:,:,:-1]=mask[:,:,:-1]&mask[:,:,1:]
 c=dict(hfacT=h,hfacU=hu,hfacV=hv,maskT=mask,maskU=hu>0,maskV=hv>0,maskW=mw,dzt=f['dzt'],dzw=f['dzw'],zt=f['zt'],zw=f['zw'],dxt=np.full(nx+4,dx),dxu=np.full(nx+4,dx),dyt=np.full(ny+4,dy),dyu=np.full(ny+4,dy),area_t=np.full((nx+4,ny+4),dx*dy),area_u=np.full((nx+4,ny+4),dx*dy),area_v=np.full((nx+4,ny+4),dx*dy),cost=np.ones(ny+4),cosu=np.ones(ny+4),xu=np.arange(-1,nx+3,dtype=LD)*dx,yu=np.arange(-1,ny+3,dtype=LD)*dy)
 c['xt']=c['xu']-dx/2;c['yt']=c['yu']-dy/2;return c

def restrict(c,f,u,v,q):
 nx,ny,nz=c['maskT'][2:-2,2:-2].shape;ix=q*np.arange(nx+1)+1;iy=q*np.arange(ny+1)+1
 wu=f['dyt'][None,2:-2,None].astype(LD)*f['dzt'].astype(LD)*f['hfacU'][ix,2:-2].astype(LD);wv=f['dxt'][2:-2,None,None].astype(LD)*f['dzt'].astype(LD)*f['hfacV'][2:-2][:,iy].astype(LD)
 au=c['dyt'][None,2:-2,None]*c['dzt']*c['hfacU'][1:nx+2,2:-2];av=c['dxt'][2:-2,None,None]*c['dzt']*c['hfacV'][2:-2,1:ny+2]
 require('normal U measures q'+str(q),wu.reshape(nx+1,ny,q,nz).sum(2),au,rtol=1e-14);require('normal V measures q'+str(q),wv.reshape(nx,q,ny+1,nz).sum(1),av,rtol=1e-14)
 ru=np.zeros_like(c['hfacU']);rv=np.zeros_like(c['hfacV']);ru[1:nx+2,2:-2]=(u[ix,2:-2]*wu).reshape(nx+1,ny,q,nz).sum(2)/np.where(au>0,au,1);rv[2:-2,1:ny+2]=(v[2:-2][:,iy]*wv).reshape(nx,q,ny+1,nz).sum(1)/np.where(av>0,av,1);return ru,rv

def order_summary(fine,coarse,area):
 fine=shear(fine,area);coarse=shear(coarse,area);nf=np.sqrt(np.sum(fine*fine*area));nc=np.sqrt(np.sum(coarse*coarse*area))
 if nf==0 or nc==0:return dict(norm_ratio=None,observed_order=None,cosine=None)
 return dict(norm_ratio=float(nc/nf),observed_order=float(np.log2(nc/nf)),cosine=float(np.sum(fine*coarse*area)/(nf*nc)))
try:
 checked(S['producer']);src=checked(S['directional_source']);tree=ast.parse(src.read_text());names={'reconstruct_w','directional','shear'};functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];namespace=dict(np=np,LD=LD);exec(compile(ast.Module(body=functions,type_ignores=[]),str(src),'exec'),namespace);reconstruct_w,directional,shear=(namespace[n] for n in ('reconstruct_w','directional','shear'))
 runtime=dict(python=sys.version,executable=sys.executable,numpy=np.__version__,platform=platform.platform(),longdouble_bits=int(np.finfo(LD).bits),longdouble_eps=str(np.finfo(LD).eps));assert runtime==S['runtime'];r['runtime']=runtime
 p=json.loads(checked(S['parent']).read_text());D=json.loads(checked(S['directional_report']).read_text());O=json.loads(checked(S['operator_report']).read_text());F=load(D['fields']);OF=load(O['fields']);f=load(p['runs'][1]['initial']);original=load(p['runs'][0]['initial']);grids={q:geometry(f,q) for q in (2,4)}
 for n in ('hfacT','hfacU','hfacV','maskT','maskU','maskV','maskW','dzt','dzw','zt','zw','dxt','dyt','dxu','dyu','area_t','area_u','area_v','cost','cosu','xu','yu','xt','yt'):require('5km geometry control '+n,grids[2][n],original[n],rtol=0,atol=0)
 directions=('zonal','meridional','vertical');old={q:{n:np.zeros_like(grids[q]['maskU'][6*(4//q)+1,2:-2],dtype=LD) for n in directions} for q in grids};cumulative={q:{n:np.zeros_like(old[q][n]) for n in directions} for q in grids};cumfine={n:np.zeros_like(F['h4-area']) for n in directions};saved={};dt=LD(str(p['runs'][1]['dt_seconds']));ab=LD(str(p['runs'][1]['settings']['AB_eps']));u,v=(f[n][...,int(f['tau'])].astype(LD) for n in ('u','v'));area=grids[4]['dyt'][2:-2,None]*grids[4]['dzt']*grids[4]['hfacU'][7,2:-2];area2=F['h2-area'];finearea=F['h4-area']
 def section(x,a,q):return (x*a).reshape(area.shape[0],q,area.shape[1]).sum(1)/np.where(area>0,area,1)
 with np.load(checked(p['runs'][1]['work_velocity_archive']),allow_pickle=False) as z:
  for index in range(192):
   fw=reconstruct_w(f,u,v)
   for q,c in grids.items():
    ru,rv=restrict(c,f,u,v,q);rw=reconstruct_w(c,ru,rv);nx,ny,nz=c['maskT'][2:-2,2:-2].shape;expected=fw[2:-2,2:-2].reshape(nx,q,ny,q,nz).mean((1,3));require('continuity commutes q'+str(q),rw[2:-2,2:-2],expected);face=6*(4//q)+1;parts=directional(c,ru,rv,rw,face);weighted={n:(LD('1.5')+ab)*parts[n]-(LD('.5')+ab)*old[q][n] for n in directions}
    for k,n in enumerate(directions):
     if q==2:
      expected=(F['h4-AB-directional'][index,k]*finearea).reshape(area2.shape[0],2,area2.shape[1]).sum(1)/np.where(area2>0,area2,1)-OF['AB-same-field-operator'][index,k];require('5km operator control '+n,weighted[n],expected)
     cumulative[q][n]+=dt*weighted[n]
    old[q]=parts
   for k,n in enumerate(directions):cumfine[n]+=dt*F['h4-AB-directional'][index,k]
   differences={n:(section(cumulative[2][n],area2,2)-section(cumfine[n],finearea,4),cumulative[4][n]-section(cumulative[2][n],area2,2)) for n in directions};allfine=sum(x[0] for x in differences.values());allcoarse=sum(x[1] for x in differences.values());summaries={n:order_summary(*x,area) for n,x in differences.items()};summaries['total']=order_summary(allfine,allcoarse,area);r['samples'].append(dict(step=index+1,seconds=(index+1)*75,order=summaries))
   if index<191:u,v=(z[f'{n}-{index:03d}'].astype(LD) for n in ('u','v'))
 for n,x in differences.items():saved[n+'-5km-minus-2p5km']=x[0];saved[n+'-10km-minus-5km']=x[1]
 saved['area']=area;last=r['samples'][-1]['order'];tail=[x['order']['total']['observed_order'] for x in r['samples'][-48:]];tail_span=max(tail)-min(tail);screen=last['total']['cosine']>=S['quadratic_model_screen']['minimum_cosine'] and S['quadratic_model_screen']['order_min']<=last['total']['observed_order']<=S['quadratic_model_screen']['order_max'] and tail_span<=S['quadratic_model_screen']['maximum_last_quarter_order_span']
 for n in ('zonal','vertical'):screen=screen and last[n]['cosine']>=S['quadratic_model_screen']['minimum_directional_cosine'] and S['quadratic_model_screen']['directional_order_min']<=last[n]['observed_order']<=S['quadratic_model_screen']['directional_order_max']
 archive=B/'passage-static-order-v2-fields.npz';assert not archive.exists();np.savez_compressed(archive,**saved);assert archive.stat().st_size<=S['budget']['maximum_archive_bytes']
 r.update(status='verified_static_order_diagnostic',terminal_order=last,last_quarter_total_order_span=tail_span,quadratic_model_screen_passed=bool(screen),fields=ref(archive),producer=ref(__file__),specification=ref(SP),parent=S['parent'],scope='One fixed savedfine velocity trajectory evaluated with2.5/5/10kmstencils after conservative staggered transport mapping.5kmgeometry/operators replay existing calculation and both maps commute withcontinuity. This tests a static leadingquadraticerror forecast; it is not an integratedfiner response or a new originalpassage gate. No ocean/AD/GPUcalls.')
except Exception as e:r.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
r['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:r.get(k) for k in ('status','seconds','checks','terminal_order','last_quarter_total_order_span','quadratic_model_screen_passed','error')}),flush=True)
if r['status']!='verified_static_order_diagnostic':raise SystemExit(1)
