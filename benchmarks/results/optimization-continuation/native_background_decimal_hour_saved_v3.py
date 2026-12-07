"""Saved-equation and independent observer audit of the precision hour."""
import ast,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
from native_wbank_spectral_audit_v1 import spectral_reference
B=Path(__file__).resolve().parent;SP=B/'native-background-decimal-hour-saved-v3-specification.json';S=json.loads(SP.read_text());OUT=B/'native-background-decimal-hour-saved-v3.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble;result=dict(status='running',pairs_checked=0,FD=[],native_steps=0,AD_calls=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item;return Path(item['path'])
def load(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(value,name):assert bool(value),name

def column(state):return {k:(np.asarray(v,dtype=LD) if isinstance(v,list) else LD(v)) for k,v in state.items()}
def cn(old,new,k,flux):
 m=np.eye(4,dtype=LD)
 for i in range(3):
  c=dt*k[i]/(2*d[i]);m[i,i]+=c/h[i];m[i,i+1]-=c/h[i];m[i+1,i]-=c/h[i+1];m[i+1,i+1]+=c/h[i+1]
 rhs=2*old-m@old;rhs[-1]+=dt*flux/h[-1]
 check(np.allclose(m@new,rhs,rtol=1e-12,atol=1e-11),'independent CN equations')

def audit(a,b):
 check(all(np.isfinite(v).all() for v in b.values()),'finite reduced state');check(np.min(b['tke'])>=0 and np.min(b['background'])>=0,'nonnegative banks')
 nmid=(a['Nsqr']+b['Nsqr'])/2;gamma=LD(settings['c_eps'])*np.sqrt(nmid/2);rate=LD(settings['c_k'])*np.sqrt(2/nmid);loss=gamma+np.r_[rate[:-1]*nmid[:-1],LD(0)]
 check(np.all(nmid>0),'stable midpoint');check(np.allclose(b['kappa'],rate*b['mean'],rtol=1e-10,atol=0),'allfour physical coefficient root')
 check(np.allclose(b['total'],b['kappa']+b['extra'],rtol=1e-12,atol=0),'separate diffusivities');check(np.allclose(b['extra'],np.r_[np.ones(3)*LD('2e-5')*b['factor'],LD(0)],rtol=1e-12,atol=0),'common background factor')
 check(0<=b['factor']<=1,'bounded factor');check(np.allclose(b['nmid'],nmid,rtol=1e-12,atol=1e-18),'midpoint diagnostic')
 for name,k,flux in [('temp',b['total'],surface),('salt',b['total'],0),('u',b['kappa'],0),('v',b['kappa'],0)]:cn(a[name],b[name],k,flux)
 nn=LD(settings['grav'])*(betaT*np.diff(b['temp'])-betaS*np.diff(b['salt']))/d[:-1];check(np.allclose(b['Nsqr'],np.r_[nn,nn[-1]],rtol=1e-11,atol=1e-14),'independent linearEOS gradient')
 um=(a['u']+b['u'])/2;vm=(a['v']+b['v'])/2;production=np.r_[b['kappa'][:-1]*((np.diff(um)/d[:-1])**2+(np.diff(vm)/d[:-1])**2),LD(0)];check(np.allclose(production,b['production'],rtol=1e-12,atol=1e-18),'midpoint squaredgradient source')
 q=np.zeros((4,4),dtype=LD)
 for i in range(3):
  c=LD(settings['alpha_tke'])*(b['kappa'][i]+b['kappa'][i+1])/(2*h[i+1]);q[i,i]-=c/width[i];q[i,i+1]+=c/width[i];q[i+1,i]+=c/width[i+1];q[i+1,i+1]-=c/width[i+1]
 check(np.allclose(q,b['q'],rtol=1e-12,atol=1e-18),'conservative transport generator');moments=spectral_reference(a['tke'],production,loss,q,dt,width)
 check(np.allclose(b['tke'],moments.y[:4,-1],rtol=1e-11,atol=1e-16) and np.allclose(b['mean'],moments.y[4:,-1]/dt,rtol=1e-11,atol=1e-16),'independent spectral moment oracle')
 work=dt*b['kappa']*nmid;work[-1]=0;bgwork=dt*b['extra']*nmid;heat=dt*gamma*b['mean'];transport=dt*q@b['mean'];scale=max(a['tke']+dt*production+np.maximum(transport,0))
 check(np.max(abs(a['tke']+dt*production+transport-b['tke']-work-heat))<=500*eps*scale,'perinterface physical bank');bgscale=np.maximum(a['background'],bgwork);check(np.all(abs(b['background']-a['background']+bgwork)<=500*eps*bgscale),'perinterface background bank')
 pe=rho*LD(settings['grav'])*np.sum((-betaT*(b['temp']-a['temp'])+betaS*(b['salt']-a['salt']))*area*h*z);boundary=-LD(settings['grav'])*rho*betaT*z[-1]*dt*surface*area
 physical=rho*np.sum(work*area*width);background=rho*np.sum(bgwork*area*width);check(abs(pe-boundary-physical-background)<=LD('464.8836089478129')/4,'explicit boundary PE budget')
 ke=[rho/2*np.sum((x['u']**2+x['v']**2)*area*h) for x in (a,b)];bank=[rho*np.sum(x['tke']*area*width) for x in (a,b)];bg=[rho*np.sum(x['background']*area*width) for x in (a,b)];shear=rho*np.sum(dt*production*area*width);heating=rho*np.sum(heat*area*width)
 bound=500*eps*(sum(abs(v) for v in ke+bank+bg)+abs(pe)+abs(physical)+abs(background)+abs(shear)+abs(heating)+abs(boundary)+1)
 check(abs(ke[1]-ke[0]+shear)<=bound,'kinetic source budget');check(abs(ke[1]-ke[0]+pe+bank[1]-bank[0]+bg[1]-bg[0]+heating-boundary)<=bound,'complete column energy budget')
 result['pairs_checked']+=1

def native_view(previous,current):
 state={k:v.astype(LD) if np.issubdtype(v.dtype,np.floating) else v.copy() for k,v in template.items()};t=int(state['tau']);old=int(state['taum1']);r=(slice(2,4),slice(2,4))
 for name in ('temp','salt','u','v','tke','Nsqr'):state[name][2:4,2:4,:,t]=current[name]
 state['Nsqr'][2:4,2:4,:,old]=previous['Nsqr']
 for name,key in [('kappaM','kappa'),('kappaH','total'),('K_diss_v','production'),('research_background_energy','background'),('research_background_kappa','extra')]:state[name][r]=current[key]
 state['P_diss_v'][r]=current['total']*current['nmid'];state['P_diss_v'][2:4,2:4,-1]=0
 state['tke_diss'][r]=current['gamma']*current['mean'];state['research_background_work'][r]=current['extra']*current['nmid'];state['research_background_factor'][r]=current['factor']
 state['research_boundary_pe_flux'][r]=-LD(settings['grav'])*rho*betaT*z[-1]*surface
 return state

try:
 parent=json.loads(checked(S['parent']).read_text());check(parent['status']=='measured' and parent['reduced_steps']==1792,'completed precision hour');primary=json.loads(checked(parent['specification']).read_text());guard=json.loads(checked(S['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean resource guard')
 checked(primary['producer']);checked(primary['column_helper']);preflight=json.loads(checked(primary['preflight']).read_text());check(preflight['status']=='verified','seven independent local native cases')
 proof=json.loads(checked(preflight['hour_verification']).read_text());check(proof['status']=='verified' and not proof['complete_hour_derivative_gate_passes'],'original failed gate retained');raw=json.loads(checked(proof['parent']).read_text());native_primary=json.loads(checked(raw['specification']).read_text());settings=raw['settings'];template=load(raw['canonical_endpoint']);initial=load(raw['initial']);normal=load(raw['normalization']);products=load(raw['native_products']);jacobian=products['jacobian']
 energy_reference=normal['energy'].astype(LD);coefficient_reference=normal['coefficient'].astype(LD);background_reference=LD(normal['background']);boundary_reference=normal['boundary'].astype(LD)
 helper=json.loads(checked(raw['specification']).read_text())['observer_helper'];checked(helper)
 observer=checked(S['observer_helper']);nodes=[node for node in ast.parse(observer.read_text()).body if isinstance(node,ast.FunctionDef) and node.name=='features'];check(len(nodes)==1,'independent frozen observer');ret=nodes[0].body[-1];check(isinstance(ret,ast.Return) and isinstance(ret.value,ast.Call) and ret.value.func.attr=='astype' and ret.value.args[0].id=='float','only final observer precision cast changes');ret.value.args[0].id='LD';exec(compile(ast.Module(body=nodes,type_ignores=[]),str(observer),'exec'))
 dt=LD(settings['dt_mom']);h=initial['dzt'].astype(LD);d=initial['dzw'].astype(LD);width=d.copy();width[-1]/=2;area=LD(initial['area_t'][2,2]);z=initial['zt'].astype(LD);surface=LD(initial['forc_temp_surface'][2,2]);rho=LD(settings['rho_0']);betaT=LD(1.67e-4);betaS=LD(.78e-3);eps=LD(np.finfo(float).eps)
 observations={}
 for response in parent['responses']:
  a=load(response['initial']);t=int(a['tau']);previous={name:a[name][2,2,:,t].astype(LD) for name in ('temp','salt','u','v','tke','Nsqr')};previous['background']=a['research_background_energy'][2,2].astype(LD)
  lines=checked(response['journal']).read_text().splitlines();check(len(lines)==256,'complete reduced journal')
  for clock,line in enumerate(lines):
   row=json.loads(line);check(row['step']==clock+1,'ordered reduced trajectory');current=column(row['state']);audit(previous,current)
   if clock==255:values=features(native_view(previous,current))
   previous=current
  reported=np.array(response['features'],dtype=LD);corrected=reported.copy();top=[111,115,119,123]
  expected_extra=dt*current['total'][-1]*current['nmid'][-1]/energy_reference[...,-1].reshape(-1)
  check(np.allclose(reported[top],expected_extra,rtol=1e-12,atol=1e-18),'identified producer surface-work reporting error')
  corrected[top]=0
  check(np.allclose(values,corrected,rtol=1e-12,atol=1e-11),'all208independent terminal observations after explicit saved correction');observations[(response['digits'],response['epsilon'],response['sign'])]=values.astype(LD)
 for item in parent['FD']:
  plus=observations[(item['digits'],item['epsilon'],1)];minus=observations[(item['digits'],item['epsilon'],-1)];fd=(plus-minus)/(2*LD(item['epsilon']));errors=[float(np.linalg.norm(fd[lo:hi]-jacobian[lo:hi,3])) for _,lo,hi in native_primary['feature_groups']];norms=item['norms'];passes=[e<=1e-8+.002*n for e,n in zip(errors,norms)];check(passes==item['groups_pass'],'independent numerical group decisions')
  result['FD'].append(dict(digits=item['digits'],epsilon=item['epsilon'],derivative=np.asarray(fd,dtype=float).tolist(),errors=errors,norms=norms,groups_pass=passes))
 check(result['pairs_checked']==1792,'all1792reduced pairs')
 first=next(r for r in result['FD'] if r['digits']==50 and r['epsilon']==.0003);second=next(r for r in result['FD'] if r['digits']==70);difference=np.array(first['derivative'])-second['derivative'];precision_errors=[float(np.linalg.norm(difference[lo:hi])) for _,lo,hi in native_primary['feature_groups']];check(all(e<=.1*(1e-8+.002*n) for e,n in zip(precision_errors,first['norms'])),'independently reconstructed50vs70precision convergence');result['precision_errors']=precision_errors
 result['saved_observer_correction']='Producer incorrectly included top physicalwork in four totalwork coordinates111/115/119/123. Verified against saved dt*kappaH_top*Nmid_top/Eref_top, then structurally zeroed to match unchanged native observer. All208features and numeric groups independently reconstructed; no model rerun.'
 result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=S['parent'],highprecision_groups_all_pass=all(all(r['groups_pass']) for r in result['FD']),original_native_gate_passes=False,scope='All1792saved independent reduced-column transitions recover CN, EOS, moment root, midpoint source, independent spectral endpoint/mean, both perinterface banks and full boundary/KE/PE/physical/background/heat budgets. Terminal observations independently reconstructed through frozen native saved-state observer; original numerical budgets retained. Native64bit failed gate unchanged.')
except Exception as e:result.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result.get(k) for k in ('status','pairs_checked','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
