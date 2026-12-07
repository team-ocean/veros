"""Analytic mixing-length cap check for the already declared smooth continuum field."""
from pathlib import Path
import ast,hashlib,json,time,traceback
import numpy as np
from background_joint_transport_spatial_oracle_v1 import reconstruct
B=Path(__file__).resolve().parent;SP=B/'background-joint-transport-continuum-cap-v3-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'background-joint-transport-continuum-cap-v3.json';assert not OUT.exists();START=time.perf_counter();L=np.longdouble
result=dict(status='running',checks=0,native_steps=0,AD_calls=0,roots_solved=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item,item['path'];return Path(item['path'])
def check(okay,name):result['checks']+=1;assert bool(okay),name
try:
 checked(SPEC['producer']);checked(SPEC['native_TKE_source']);spatial=json.loads(checked(SPEC['spatial_reference']).read_text());eight=json.loads(checked(SPEC['eight_cell_reference']).read_text());parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text());settings=parent['settings']
 with np.load(checked(parent['cases'][0]['initial']),allow_pickle=False) as z:a={n:z[n] for n in z.files}
 check(spatial['status']=='verified' and not spatial['spatial_screen_passed'] and eight['status']=='verified' and not eight['resolved_pair_screen_passed'],'verified spatial failures retained')
 with np.load(checked(SPEC['unperturbed_initial']),allow_pickle=False) as z:base={n:z[n] for n in z.files}
 checked(SPEC['oracle']);source=checked(SPEC['cn_helper']);node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='cn');exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),globals())
 tau=int(a['tau']);profile=a['tke'][2,2,:,tau].astype(L);n=a['Nsqr'][2,2,:,tau].astype(L);length=np.minimum(-a['zw'].astype(L)+a['dzw'].astype(L)/2,L(a['ht'][2,2])+a['zw'].astype(L));check(np.all(n>0) and np.all(length>0),'original stable positive geometric cap')
 # Re-express the saved positive squared-sine continuation independently through its exact moments.
 pi=L(np.pi);c2=(3+np.sqrt(9-pi*pi/2))/2;d2=pi*pi/(4*c2);c=np.sqrt(c2);d=np.sqrt(d2);peak=(c+d)**2;other=3+d2/2+pi;check(abs(peak-other)<=500*np.finfo(float).eps*peak,'independent algebraic maximum agrees')
 critical=np.full(4,np.inf,dtype=L);positive=profile>0;critical[positive]=n[positive]*length[positive]**2/(2*profile[positive]);ratio=np.sqrt(2*profile*peak/n)/length;limiting=int(np.argmax(ratio));check(profile[1]==0 and ratio[1]==0,'exact empty initial level retained')
 nodes,weights=np.polynomial.legendre.leggauss(32);records=[]
 for nx in (2,8):
  dx=L(200000)/nx;center=(np.arange(nx,dtype=L)-L('.5'))*dx;points=center[:,None]+dx*nodes/2;factor=np.sum((c+d*np.sin(2*pi*points/L(200000)))**2*weights,axis=1)/2;energy=factor[:,None]*profile;cap=np.sqrt(2*energy/n)/length;maximum=float(cap.max());old=next(v for v in (spatial['solutions'] if nx==2 else eight['solutions']) if v.get('nx')==nx and v['control']==1.)
  data=reconstruct(a,base,nx,1.,settings);k=np.array(old['viscosity']);extra=np.r_[np.full(3,2e-5),0.];h=np.asarray(data['h'],float);spacing=np.asarray(data['d'],float);dt=settings['dt_mom'];before_t=np.asarray(data['pre']['temp'],float);before_s=np.asarray(data['pre']['salt'],float)
  temp=cn(before_t,k+extra,h,spacing,dt,np.full(nx,a['forc_temp_surface'][2,2]));reference=before_s[:,:1];salt=cn(before_s-reference,k+extra,h,spacing,dt,np.full(nx,a['forc_salt_surface'][2,2]))+reference
  def stratification(t,salt):
   values=L(settings['grav'])*(L(1.67e-4)*np.diff(t.astype(L),axis=1)-L(.78e-3)*np.diff(salt.astype(L),axis=1))/spacing[:3].astype(L);return np.concatenate((values,values[:,-1:]),axis=1)
  mid=(stratification(before_t,before_s)+stratification(temp,salt))/2;mean=k.astype(L)*np.sqrt(mid/2)/L(settings['c_k']);mean_maximum=float(np.max(np.sqrt(2*mean/mid)/length));combined=max(maximum,mean_maximum)
  check(abs(combined-old['maximum_internal_cap_fraction'])<=500*np.finfo(float).eps*max(1,combined),'saved initial-or-mean discrete cap reproduced')
  records.append(dict(nx=nx,maximum_initial_cap_fraction=maximum,maximum_mean_cap_fraction=mean_maximum,reconstructed_combined_cap_fraction=combined,saved_initial_or_mean_cap_fraction=old['maximum_internal_cap_fraction'],horizontal_factor_maximum=float(factor.max())))
 allowed=bool(np.max(ratio)<primary['physical_criteria']['maximum_internal_cap_fraction']);check((peak<np.min(critical))==allowed,'independent critical-energy criterion agrees')
 e0=float(profile[limiting]*peak);ecrit=float(n[limiting]*length[limiting]**2/2);native_length=float(max(settings['mxl_min'],min(np.sqrt(2*e0/float(n[limiting])),float(length[limiting]))));native_kappa=settings['c_k']*native_length*np.sqrt(e0);uncapped_kappa=settings['c_k']*np.sqrt(2/float(n[limiting]))*e0
 result.update(status='verified',continuum_inactive_cap_gate_passed=allowed,declared_horizontal_factor_maximum=float(peak),critical_horizontal_factors=[None if not np.isfinite(v) else float(v) for v in critical],geometric_length_limits_m=length.astype(float).tolist(),continuum_initial_cap_fractions=ratio.astype(float).tolist(),maximum_continuum_initial_cap_fraction=float(np.max(ratio)),limiting_interface=limiting,peak_energy=e0,cap_activation_energy=ecrit,peak_uncapped_viscosity=uncapped_kappa,peak_native_capped_viscosity=native_kappa,peak_native_to_uncapped_viscosity_ratio=native_kappa/uncapped_kappa,saved_discrete_caps=records,native_mixing_length_floor=settings['mxl_min'],decision='Park this fixed smooth continuum continuation under the uncapped joint-moment model; further grid refinement cannot retain the original inactive-cap assumption.' if not allowed else 'Initial continuum upper cap remains inactive; select a separate spatial-error discriminator before another grid expansion.',scope='Analytic initial upper-cap bound for the exact previously declared squared-sine field, original vertical profile/stratification/geometry and strict<1criterion. No new grid integration, roots or AD. Saved2/8cellinitial-or-mean caps reproduced with quadrature, conditional CNand previously verified constitutive root coefficients. No new roots, moments or model steps. Native capped coefficient shown only at the continuum peak; full capped mixing/heat/transport evolution and floor at initially empty cells remain unverified.')
except Exception:result.update(status='failed',error=traceback.format_exc())
finally:
 result.update(producer=ref(__file__),specification=ref(SP),seconds=time.perf_counter()-START);OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','checks','continuum_inactive_cap_gate_passed','maximum_continuum_initial_cap_fraction','limiting_interface','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
