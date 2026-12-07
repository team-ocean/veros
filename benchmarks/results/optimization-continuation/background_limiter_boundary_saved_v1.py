"""Independent one-sided cone derivatives at exhausted background funds."""
import ast,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
B=Path(__file__).resolve().parent;SP=B/'background-limiter-boundary-saved-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'background-limiter-boundary-saved-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble;result=dict(status='running',checks=0,ordinary_checked=0,native_steps=0,AD_calls=0,directions=[])
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item;return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(condition,name):result['checks']+=1;assert bool(condition),name

def calculate(z,p):
 blocks=[[] for _ in range(6)];derivatives=[[] for _ in range(6)];factors=[]
 for i in range(2,4):
  for j in range(2,4):
   h,d=(a[n].astype(LD) for n in ('dzt','dzw'));t=int(a['tau']);temp0=a['temp'][i,j,:,t].astype(LD);salt0=a['salt'][i,j,:,t].astype(LD);n0=a['Nsqr'][i,j,:,t].astype(LD);k=b['kappaM'][i,j].astype(LD);flux=LD(a['forc_temp_surface'][i,j]);dt=LD(settings['dt_mom']);g=LD(settings['grav']);bt=LD(constants['betaT']);bs=LD(constants['betaS']);bank=LD(parent['bank_reference'])*np.r_[np.array(z,dtype=LD),LD(0)]
   def trial(f):
    extra=np.r_[np.full(3,LD('2e-5')*LD(f)),LD(0)];m=solver['matrix'](k+extra,h,d,dt/2);rhs=(2*np.eye(4,dtype=LD)-m)@temp0;rhs[-1]+=dt*flux/h[-1];temp=solver['solve'](m,rhs);salt=solver['solve'](m,(2*np.eye(4,dtype=LD)-m)@salt0);n=g*(bt*np.diff(temp)-bs*np.diff(salt))/d[:-1];n=np.r_[n,n[-1]];mid=(n0+n)/2;debit=dt*extra*mid;return m,temp,salt,n,mid,debit
   m0,tzero,szero,nzero,midzero,_=trial(0);capacity=dt*LD('2e-5')*midzero[:-1];check(np.all(capacity>0),'strict positive zero-bank work capacities')
   df=np.min(LD(parent['bank_reference'])*np.asarray(p,dtype=LD)/capacity);dk=np.r_[np.full(3,LD('2e-5')),LD(0)];dm=solver['matrix'](dk,h,d,dt/2)-np.eye(4,dtype=LD);tf=solver['solve'](m0,-dm@(tzero+temp0));sf=solver['solve'](m0,-dm@(szero+salt0));nf=g*(bt*np.diff(tf)-bs*np.diff(sf))/d[:-1];nf=np.r_[nf,nf[-1]];d_debit=np.r_[capacity*df,LD(0)];d_remaining=LD(parent['bank_reference'])*np.r_[np.asarray(p,dtype=LD),LD(0)]-d_debit
   if np.any(bank[:-1]==0):factor=LD(0)
   elif np.all(trial(1)[-1][:-1]<=bank[:-1]):factor=LD(1)
   else:factor=LD(brentq(lambda f:float(np.max(trial(f)[-1][:-1]-bank[:-1])),0.,1.,xtol=1e-15,rtol=1e-14))
   _,temp,salt,n,mid,debit=trial(factor);remaining=bank-debit;check(np.all(remaining>=-500*LD(np.finfo(float).eps)*np.maximum(bank,debit)),'feasible independent ordinary response')
   values=(factor,temp,salt-35,n/n0,debit/LD(parent['bank_reference']),remaining/LD(parent['bank_reference']));direction=(df,tf*df,sf*df,nf*df/n0,d_debit/LD(parent['bank_reference']),d_remaining/LD(parent['bank_reference']))
   for group in range(6):blocks[group].append(values[group]);derivatives[group].append(direction[group])
   factors.append(float(df))
 return np.concatenate([np.asarray(v,dtype=LD).ravel() for v in blocks]),np.concatenate([np.asarray(v,dtype=LD).ravel() for v in derivatives]),factors

try:
 parent=json.loads(checked(S['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text());checked(primary['producer']);checked(primary['policy']);check(parent['status']=='measured' and parent['operator_evaluations']==10 and parent['AD_calls']==3 and parent['new_model_steps']==0,'complete bounded boundary products');guard=json.loads(checked(S['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean resource guard')
 prior=json.loads(checked(primary['prerequisite']).read_text());native=json.loads(checked(prior['parent']).read_text());native_spec=json.loads(checked(native['specification']).read_text());calproof=json.loads(checked(native_spec['spectral_oracle_verification']).read_text());cal=json.loads(checked(calproof['specification']).read_text());solver=dict(np=np,LD=LD)
 nodes=[n for n in ast.parse(checked(cal['solver_helper']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('matrix','solve')];check(len(nodes)==2,'independent dense CN functions');exec(compile(ast.Module(body=nodes,type_ignores=[]),'frozen-CN','exec'),solver)
 constants={}
 for node in ast.parse(checked(cal['eos']).read_text()).body:
  if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),'frozen-EOS','eval'),{},constants)
 a,b=read(parent['initial']),read(parent['endpoint']);settings=parent['settings'];saved=read(parent['arrays']);check(saved['baseline'].shape==(84,),'complete original operator observer');groups=primary['feature_groups'];crit=primary['criteria'];oracle=[]
 baseline,_,_=calculate(np.zeros(3),np.ones(3));check(np.allclose(saved['baseline'],baseline,rtol=crit['primal_rtol'],atol=crit['primal_atol']),'independent zero-bank primal');result['ordinary_checked']+=1
 for index,p in enumerate(saved['directions']):
  _,truth,factors=calculate(np.zeros(3),p);oracle.append(truth);jvp=saved['JVP'][index].astype(LD);errors=[float(np.linalg.norm(jvp[lo:hi]-truth[lo:hi])) for _,lo,hi in groups];norms=[float(np.linalg.norm(truth[lo:hi])) for _,lo,hi in groups];passes=[e<=crit['FD_absolute']+crit['FD_relative']*n for e,n in zip(errors,norms)];finite=[]
  for epsilon in primary['FD_scales']:
   point=p*epsilon;row=next(i for i,z in enumerate(saved['controls']) if np.array_equal(z,point));observed,_,_=calculate(point,p);check(np.allclose(saved['FD_features'][row],observed,rtol=crit['primal_rtol'],atol=crit['primal_atol']),'independent positive ordinary response');result['ordinary_checked']+=1;fd=(saved['FD_features'][row].astype(LD)-saved['baseline'].astype(LD))/LD(epsilon);ef=[float(np.linalg.norm(fd[lo:hi]-truth[lo:hi])) for _,lo,hi in groups];pf=[e<=crit['FD_absolute']+crit['FD_relative']*n for e,n in zip(ef,norms)];finite.append(dict(epsilon=epsilon,errors=ef,groups_pass=pf))
  result['directions'].append(dict(direction=p.tolist(),JVP_factor=saved['JVP'][index,:4].tolist(),independent_right_factor=factors,JVP_errors=errors,JVP_groups_pass=passes,ordinary_right_FD=finite,minimum_JVP_remaining_derivative=float(np.min(jvp[68:84]))))
 defect=oracle[2]-oracle[0]-oracle[1];actual=saved['JVP'][2]-saved['JVP'][0]-saved['JVP'][1];check(np.linalg.norm(defect[:4])>.1,'independent cone derivative nonadditive');check(np.max(abs(actual))<1e-10,'native JVP linearity retained');check(all(all(f['groups_pass']) for row in result['directions'] for f in row['ordinary_right_FD']),'one-sided original-scale differences verify true cone derivatives');check(result['ordinary_checked']==7,'all ordinary responses independently verified')
 result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=S['parent'],right_derivative_additivity_defect=float(np.linalg.norm(defect[:4])),native_JVP_additivity_defect=float(np.max(abs(actual))),boundary_Frechet_derivative_exists=False,actual_JVPs_match_physical_right_directions=all(all(row['JVP_groups_pass']) for row in result['directions']),decision='At the exactzero-background corner the admissible cone derivative is a minimum of funding/capacity ratios and is nonadditive. No single Frechet Jacobian/adjoint can represent it. Native implicit max-root JVPs remain linear and disagree with physical right directions. Strict active/ample and finite-hour results unchanged. Scope boundary products as unsupported; any future physical right-product API must keep the chosen admissible direction explicit.',scope='Actualnative background suboperator with frozen physicaldiffusivity on one saved heating case, three admissible funding directions and original two one-sided scales. Independent denseCN, analytic cone derivatives and allseven ordinary responses checked. No complete timestep/global claim.')
except Exception as e:result.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result.get(k) for k in ('status','ordinary_checked','boundary_Frechet_derivative_exists','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
