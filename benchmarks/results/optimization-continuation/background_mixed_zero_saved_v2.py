"""Independent dense-CN, unique-active right-derivative and VJP oracle."""
import ast,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
B=Path(__file__).resolve().parent;SP=B/'background-mixed-zero-saved-v2-specification.json';S=json.loads(SP.read_text());OUT=B/'background-mixed-zero-saved-v2.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
r=dict(status='running',checks=0,ordinary_checked=0,AD_calls=0,native_steps=0,cases=[])
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):assert ref(i['path'])==i,i['path'];return Path(i['path'])
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(c,n):r['checks']+=1;assert bool(c),n

def calculate(z):
 groups=[[] for _ in range(6)];jacgroups=[[] for _ in range(6)];actives=[];bounds=[]
 for i in range(2,4):
  for j in range(2,4):
   h,d=(a[n].astype(LD) for n in ('dzt','dzw'));tau=int(a['tau']);T=a['temp'][i,j,:,tau].astype(LD);salt=a['salt'][i,j,:,tau].astype(LD);n0=a['Nsqr'][i,j,:,tau].astype(LD);k=b['kappaM'][i,j].astype(LD);flux=LD(a['forc_temp_surface'][i,j]);dt=LD(settings['dt_mom']);g=LD(settings['grav']);bt=LD(constants['betaT']);bs=LD(constants['betaS']);B0=LD(parent['bank_reference']);bank=B0*np.r_[np.asarray(z,dtype=LD),LD(0)];dk=np.r_[np.full(3,LD('2e-5')),LD(0)];dm=solver['matrix'](dk,h,d,dt/2)-np.eye(4,dtype=LD)
   def trial(f):
    f=LD(f);extra=dk*f;m=solver['matrix'](k+extra,h,d,dt/2);rhs=(2*np.eye(4,dtype=LD)-m)@T;rhs[-1]+=dt*flux/h[-1];temp=solver['solve'](m,rhs);snew=solver['solve'](m,(2*np.eye(4,dtype=LD)-m)@salt);n=g*(bt*np.diff(temp)-bs*np.diff(snew))/d[:-1];n=np.r_[n,n[-1]];mid=(n0+n)/2;debit=dt*extra*mid;tf=solver['solve'](m,-dm@(temp+T));sf=solver['solve'](m,-dm@(snew+salt));nf=g*(bt*np.diff(tf)-bs*np.diff(sf))/d[:-1];nf=np.r_[nf,nf[-1]];debit_f=dt*dk*(mid+f*nf/2)
    return temp,snew,n,debit,tf,sf,nf,debit_f
   full=trial(1)[3];ample=bool(np.all(full[:-1]<bank[:-1]));zero=np.flatnonzero(np.asarray(z)==0)
   if len(zero):check(len(zero)==1,'one unique depleted bank');factor=LD(0)
   elif ample:factor=LD(1)
   else:factor=LD(brentq(lambda f:float(np.max(trial(f)[3][:-1]-bank[:-1])),0,1,xtol=np.nextafter(0.,1.),rtol=4*np.finfo(float).eps))
   temp,snew,n,debit,tf,sf,nf,debit_f=trial(factor);remaining=bank-debit;scale=np.maximum(abs(bank),abs(debit));budget=crit['bank_eps_multiplier']*LD(np.finfo(float).eps)*scale;check(np.all(remaining>=-budget),'independent nonnegative bank');check(np.all(n>0),'stable independent stratification')
   fgradient=np.zeros(3,dtype=LD)
   if not ample:
    margin=debit[:-1]-bank[:-1];active=int(np.argmax(margin));others=np.delete(margin,active);check(np.all(others<margin[active]-LD('1e-12')*B0),'unique active work constraint');check(debit_f[active]>0,'positive active work slope');fgradient[active]=B0/debit_f[active]
    if len(zero):check(active==int(zero[0]),'depleted interface selects active limit')
   else:active=None
   jacdebit=debit_f[:,None]*fgradient[None,:];jacbank=np.vstack((np.eye(3,dtype=LD),np.zeros((1,3),dtype=LD)))*B0
   values=(np.atleast_1d(factor),temp,snew-35,n/n0,debit/B0,remaining/B0);derivatives=(fgradient[None,:],tf[:,None]*fgradient,sf[:,None]*fgradient,nf[:,None]*fgradient/n0[:,None],jacdebit/B0,(jacbank-jacdebit)/B0)
   for kx in range(6):groups[kx].append(values[kx]);jacgroups[kx].append(derivatives[kx])
   check(abs(np.dot(h,temp-T)-dt*flux)<=LD('1e-11')+LD('1e-12')*abs(dt*flux),'dense CN temperature inventory and surface input');check(abs(np.dot(h,snew-salt))<=LD('1e-11'),'dense CN salt inventory');actives.append(active);bounds.append(float(np.min(remaining)))
 return np.concatenate([np.asarray(x,dtype=LD).ravel() for x in groups]),np.concatenate([np.asarray(x,dtype=LD).reshape(-1,3) for x in jacgroups]),actives,bounds

def grouped(actual,truth):
 errors=[float(np.linalg.norm(actual[lo:hi]-truth[lo:hi])) for _,lo,hi in groups];norms=[float(np.linalg.norm(truth[lo:hi])) for _,lo,hi in groups];return errors,[e<=crit['FD_absolute']+crit['FD_relative']*n for e,n in zip(errors,norms)]
def physical(features,z):
 check(np.isfinite(features).all() and np.all((features[:4]>=0)&(features[:4]<=1)),'native finite admissible factor');debit=features[52:68].reshape(4,4).astype(LD)*LD(parent['bank_reference']);remaining=features[68:84].reshape(4,4).astype(LD)*LD(parent['bank_reference']);bank=np.broadcast_to(np.r_[np.asarray(z,dtype=LD),LD(0)]*LD(parent['bank_reference']),(4,4));bound=crit['bank_eps_multiplier']*LD(np.finfo(float).eps)*np.maximum(abs(bank),abs(debit));check(np.all(remaining>=-bound),'native ordinary bank nonnegative');check(np.all(abs(remaining+debit-bank)<=bound),'native bank debit accounting')
try:
 checked(S['producer']);parent=json.loads(checked(S['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text());check(parent['status']=='measured' and parent['operator_evaluations']==40 and parent['AD_calls']==14 and parent['new_model_steps']==0,'complete bounded native batch');checked(primary['producer']);checked(primary['policy']);guard=json.loads(checked(S['parent_guard']).read_text());check(list(guard)==['resource_budget'],'clean native worker guard')
 for item in S['bound_inputs']:checked(item)
 solver=dict(np=np,LD=LD);nodes=[n for n in ast.parse(checked(S['solver_helper']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('matrix','solve')];check(len(nodes)==2,'independent dense CN functions');exec(compile(ast.Module(body=nodes,type_ignores=[]),'independent-dense-CN','exec'),solver);constants={}
 for node in ast.parse(checked(S['eos']).read_text()).body:
  if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),'frozen-EOS','eval'),{},constants)
 a,b=load(parent['initial']),load(parent['endpoint']);settings=parent['settings'];groups=primary['feature_groups'];crit=primary['criteria']
 allproducts=True;allfd=True;alltranspose=True;allright=True
 for row in parent['cases']:
  z=load(row['arrays']);point=z['point'];truth,jac,active,mins=calculate(point);check(np.allclose(z['baseline'],truth,rtol=crit['primal_rtol'],atol=crit['primal_atol']),'independent baseline primal');physical(z['baseline'],point);r['ordinary_checked']+=1
  trans=jac.T@z['seed'].astype(LD);transpose=bool(np.allclose(z['VJP'],trans,rtol=crit['transpose_rtol'],atol=crit['transpose_atol']));alltranspose &= transpose;directions=[]
  for index,p in enumerate(z['directions']):
   expected=jac@p.astype(LD);actual=z['JVP'][index].astype(LD);errors,passes=grouped(actual,expected);allproducts &= all(passes);finite=[]
   for epsilon in primary['FD_scales']:
    records=[(i,meta) for i,meta in enumerate(row['FD']) if meta['direction']==index and meta['epsilon']==epsilon]
    values={}
    for i,meta in records:
     val,_,_,_=calculate(z['controls'][i]);check(np.allclose(z['FD_features'][i],val,rtol=crit['primal_rtol'],atol=crit['primal_atol']),'independent ordinary response');physical(z['FD_features'][i],z['controls'][i]);values[meta['sign']]=z['FD_features'][i].astype(LD);r['ordinary_checked']+=1
    fd=(values[1]-values[-1])/(2*LD(epsilon)) if row['central'] else (values[1]-z['baseline'].astype(LD))/LD(epsilon);fe,fp=grouped(fd,expected);allfd &= all(fp);finite.append(dict(epsilon=epsilon,errors=fe,groups_pass=fp))
   if row['zero_interface'] is not None:
    empty=actual[68:84].reshape(4,4)[:,row['zero_interface']];tangent_bound=crit['bank_eps_multiplier']*LD(np.finfo(float).eps)*np.maximum(1,np.max(abs(actual[52:84])));right=bool(np.all(empty>=-tangent_bound));allright &= right;minimum=float(np.min(empty))
   else:right=None;minimum=None
   directions.append(dict(direction=p.tolist(),independent_factor_derivative=[float(x) for x in expected[:4]],JVP_errors=errors,JVP_groups_pass=passes,ordinary_FD=finite,empty_bank_tangent_nonnegative=right,minimum_empty_bank_derivative=minimum))
  if row['zero_interface'] is not None:
   check(np.max(abs(z['JVP'][2]-z['JVP'][0]-z['JVP'][1]))<1e-10,'native product additivity at unique limit');check(np.max(abs(jac@z['directions'][2]-jac@z['directions'][0]-jac@z['directions'][1]))<1e-10,'physical right derivative additive at unique limit')
  r['cases'].append(dict(label=row['label'],zero_interface=row['zero_interface'],active_interfaces=active,minimum_independent_remaining=mins,baseline_factor=z['baseline'][:4].tolist(),directions=directions,VJP_expected=[float(x) for x in trans],VJP_actual=z['VJP'].tolist(),VJP_matches=transpose))
 check(r['ordinary_checked']==26,'all26ordinary points independently verified');admit=bool(allproducts and allfd and alltranspose and allright)
 r.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=S['parent'],mixed_zero_right_products_admitted=admit,all_native_JVP_groups_pass=bool(allproducts),all_original_scale_FD_groups_pass=bool(allfd),all_VJP_checks_pass=bool(alltranspose),all_depleted_bank_tangents_feasible=bool(allright),decision='Admit only the tested unique-active feasible-cone suboperator products if all original groups and physical checks pass. The all-zero corner remains nonadditive and unsupported. No fullcoupled timestep/global/Frechet-gradient adoption follows; next require an independently checked native coupled mixed-zero preflight.' if admit else 'Retain mixed-zero product/physical failure and localize the derivative rule before coupled composition. Do not alter original tolerances or reinterpret negative tangents in alreadypositive banks as depleted-bank violations.',scope='Three unique depleted internalWbank points and one strictlypositive control, frozenphysicaldiffusivity on archived nativeheating state. Independent denseCN, unique-active implicit work derivative and full three-column transpose, all26ordinary points. No new native model or AD calls in verifier.')
except Exception as e:r.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
r['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:r.get(k) for k in ('status','seconds','checks','ordinary_checked','mixed_zero_right_products_admitted','all_native_JVP_groups_pass','all_original_scale_FD_groups_pass','all_VJP_checks_pass','error')}),flush=True)
if r['status']!='verified':raise SystemExit(1)
