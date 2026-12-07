"""Seventy-digit conditional reference for one coupled finite-energy mixing step."""
import ast,hashlib,json,time,traceback
from pathlib import Path
from decimal import Decimal as D,localcontext,getcontext
import decimal
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'native-background-decimal-history-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-background-decimal-history-v1.json';assert not OUT.exists();START=time.perf_counter();getcontext().prec=70
ZERO=D(0);ONE=D(1);TWO=D(2);result=dict(status='running',stage='source',checks=0,root_solves=0,residual_evaluations=0,new_native_steps=0,AD_calls=0,roots=[])
def ref(p):
 p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def dec(x):return D.from_float(float(x))
def check(condition,name):
 result['checks']+=1;assert bool(condition),name
def save():
 result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n')
def dot(x,y):return sum((a*b for a,b in zip(x,y,strict=True)),ZERO)
def mv(a,x):return [dot(r,x) for r in a]
def mm(a,b):return [[sum((a[i][k]*b[k][j] for k in range(4)),ZERO) for j in range(4)] for i in range(4)]
def identity():return [[ONE if i==j else ZERO for j in range(4)] for i in range(4)]
def solve(a,b):
 a=[list(r)+[v] for r,v in zip(a,b,strict=True)];n=len(b)
 for j in range(n):
  pivot=max(range(j,n),key=lambda i:abs(a[i][j]));assert a[pivot][j]!=0;a[j],a[pivot]=a[pivot],a[j]
  for i in range(j+1,n):
   factor=a[i][j]/a[j][j]
   for k in range(j,n+1):a[i][k]-=factor*a[j][k]
 x=[ZERO]*n
 for i in range(n-1,-1,-1):x[i]=(a[i][n]-sum((a[i][j]*x[j] for j in range(i+1,n)),ZERO))/a[i][i]
 return x
def cn(old,kappa,surface=ZERO):
 a=identity()
 for i in range(3):
  c=dt*kappa[i]/(TWO*d[i]);a[i][i]+=c/h[i];a[i][i+1]-=c/h[i];a[i+1][i+1]+=c/h[i+1];a[i+1][i]-=c/h[i+1]
 rhs=[TWO*old[i]-v for i,v in enumerate(mv(a,old))];rhs[-1]+=dt*surface/h[-1]
 return solve(a,rhs)
def moments(old,source,matrix):
 a=[[dt*v for v in row] for row in matrix];norm=max(sum(abs(v) for v in row) for row in a);assert norm<D('.25');power=identity();phi1=[[ZERO]*4 for _ in range(4)];phi2=[[ZERO]*4 for _ in range(4)];factorial=ONE
 for k in range(256):
  term1=[[v/factorial for v in row] for row in power];term2=[[v/(factorial*D(k+2)) for v in row] for row in power]
  for i in range(4):
   for j in range(4):phi1[i][j]+=term1[i][j];phi2[i][j]+=term2[i][j]
  if k>2 and max(abs(v) for row in term1 for v in row)<D('1e-58'):break
  power=mm(power,a);factorial*=D(k+2)
 else:raise AssertionError('moment series term cap')
 rate=[v+s for v,s in zip(mv(matrix,old),source,strict=True)];end=[x+dt*v for x,v in zip(old,mv(phi1,rate),strict=True)];mean=[x+dt*v for x,v in zip(old,mv(phi2,rate),strict=True)];return end,mean,k

def evaluate(x,bank):
 kappa=x[:4];fraction=x[4] if branch=='limited' else (ONE if branch=='ample' else ZERO);total=[kappa[i]+(background*fraction if i<3 else ZERO) for i in range(4)];temp=cn(T0,total,flux);salt=cn([v-S0[0] for v in S0],total);salt=[v+S0[0] for v in salt];newN=[g*(bt*(temp[i+1]-temp[i])-bs*(salt[i+1]-salt[i]))/d[i] for i in range(3)];newN.append(newN[-1]);mid=[(a+b)/TWO for a,b in zip(N0,newN,strict=True)];assert min(mid)>0;rate=[ck*(TWO/n).sqrt() for n in mid];gamma=[ce*(n/TWO).sqrt() for n in mid];loss=[gamma[i]+(rate[i]*mid[i] if i<3 else ZERO) for i in range(4)];u=cn(U0,kappa);v=cn(V0,kappa);um=[(a+b)/TWO for a,b in zip(U0,u,strict=True)];vm=[(a+b)/TWO for a,b in zip(V0,v,strict=True)];production=[kappa[i]*(((um[i+1]-um[i])/d[i])**2+((vm[i+1]-vm[i])/d[i])**2) for i in range(3)]+[ZERO];q=[[ZERO]*4 for _ in range(4)]
 for i in range(3):
  c=alpha*(kappa[i]+kappa[i+1])/(TWO*h[i+1]);q[i][i]-=c/width[i];q[i][i+1]+=c/width[i];q[i+1][i]+=c/width[i+1];q[i+1][i+1]-=c/width[i+1]
 matrix=[[q[i][j]-(loss[i] if i==j else ZERO) for j in range(4)] for i in range(4)];end,mean,terms=moments(E0,production,matrix);res=[(kappa[i]-rate[i]*mean[i])/scales[i] for i in range(4)];res=res+[(dt*background*fraction*mid[2]-bank[2])/bank[2]] if branch=='limited' else res;bgwork=[dt*background*fraction*mid[i] if i<3 else ZERO for i in range(4)];work=[dt*kappa[i]*mid[i] if i<3 else ZERO for i in range(4)];heat=[dt*gamma[i]*mean[i] for i in range(4)];transport=[dt*v for v in mv(q,mean)];balance=[E0[i]+dt*production[i]+transport[i]-end[i]-work[i]-heat[i] for i in range(4)];physical=mass*dot(work,width)
 return res,dict(kappa=kappa,fraction=fraction,temp=temp,salt=salt,u=u,v=v,Nsqr=newN,mid=mid,energy=end,mean=mean,production=production,background_remaining=[bank[i]-bgwork[i] for i in range(4)],physical_work_J=physical,maximum_physical_balance=max(abs(v) for v in balance),transport_global=dot(transport,width),terms=terms)
def root(bank,guess,label):
 result['root_solves']+=1;assert result['root_solves']<=SPEC['budget']['maximum_root_solves'];x=list(guess)
 for iteration in range(12):
  residual,value=evaluate(x,bank);result['residual_evaluations']+=1;assert result['residual_evaluations']<=SPEC['budget']['maximum_residual_evaluations'];error=max(abs(v) for v in residual)
  if error<D('1e-48'):break
  dimension=len(x);jac=[[ZERO]*dimension for _ in range(dimension)]
  for j in range(dimension):
   step=max(abs(x[j])*D('1e-24'),D('1e-30'));plus=list(x);minus=list(x);plus[j]+=step;minus[j]-=step;rp,_=evaluate(plus,bank);rm,_=evaluate(minus,bank);result['residual_evaluations']+=2
   for i in range(dimension):jac[i][j]=(rp[i]-rm[i])/(TWO*step)
  update=solve(jac,[-r for r in residual]);fraction=ONE
  for _ in range(20):
   candidate=[a+fraction*b for a,b in zip(x,update,strict=True)]
   if min(candidate[:4])>0 and (len(candidate)==4 or ZERO<candidate[4]<ONE):break
   fraction/=TWO
  else:raise AssertionError('positive root step')
  x=candidate
 else:raise AssertionError('root iteration cap')
 check(min(value['energy'])>=0 and min(value['mean'])>=0,'positive exact moments');check(value['maximum_physical_balance']<D('1e-45'),'physical source transport work heat balance');check(abs(value['transport_global'])<D('1e-55'),'conservative weighted transport')
 correction=ZERO
 if branch=='ample':check(min(value['background_remaining'][:3])>0 and value['fraction']==1,'ample background budget')
 elif branch=='limited':
  check(abs(value['background_remaining'][2])<D('1e-55') and min(value['background_remaining'][:2])>0 and ZERO<value['fraction']<ONE,'unique limiting background budget');correction=value['background_remaining'][2];value['background_remaining'][2]=ZERO
 else:check(value['fraction']==0 and bank[2]==0 and value['background_remaining']==bank,'unique-empty branch')
 result['roots'].append(dict(label=label,branch=branch,iterations=iteration,normalized_residual=str(error),physical_work_J_decimal=str(value['physical_work_J']),kappa=[str(v) for v in x[:4]],fraction=str(value['fraction']),maximum_physical_balance=str(value['maximum_physical_balance']),constraint_transfer_correction=str(correction),series_terms=value['terms']))
 if result['root_solves']%20==0:save()
 return value

def run():
 global dt,h,d,width,mass,g,bt,bs,ck,ce,alpha,background,T0,S0,U0,V0,N0,E0,flux,scales,branch
 checked(SPEC['producer']);local=json.loads(checked(SPEC['local_verification']).read_text());check(local['status']=='verified' and local['conditional_local_reference_admitted'],'independent local reference admitted');raw=json.loads(checked(SPEC['native_report']).read_text());native_proof=json.loads(checked(SPEC['native_verification']).read_text());check(native_proof['status']=='verified' and native_proof['candidate_forward_products_admitted'] and not native_proof['candidate_positive_Taylor_gate_passed'],'native forward pass and Taylor failure bound');base=read(raw['baseline']['initial']);tau=int(base['tau']);settings=raw['settings'];fine=raw['prefix_settings'];constants={}
 for node in ast.parse(checked(SPEC['eos']).read_text()).body:
  if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),'frozenEOS','eval'),{},constants)
 for item in SPEC['sources']:checked(item)
 for n in ['temp','salt','u','v','tke','Nsqr']:
  x=base[n][2:4,2:4,:,tau];check(np.array_equal(x,np.broadcast_to(x[0,0],x.shape)),'homogeneous initial '+n)
 h=[dec(v) for v in base['dzt']];d=[dec(v) for v in base['dzw']];width=list(d);width[-1]/=TWO;mass=dec(settings['rho_0'])*sum(dec(v) for v in base['area_t'][2:4,2:4].ravel());g=dec(settings['grav']);bt=dec(constants['betaT']);bs=dec(constants['betaS']);ck=dec(settings['c_k']);ce=dec(settings['c_eps']);alpha=dec(settings['alpha_tke']);background=dec(2e-5);flux=dec(base['forc_temp_surface'][2,2]);bank_ref=dec(SPEC['background_reference']);base_bank=[dec(v) for v in base['research_background_energy'][2,2]];native_states=[read(v) for v in raw['baseline']['states']];result['trajectories']=[]
 cases=[dict(label='baseline',bank=base_bank,epsilon=None,sign=0,family='baseline'),dict(label='derivative--1',bank=base_bank[:2]+[base_bank[2]-D('1e-7')*bank_ref,base_bank[3]],epsilon=1e-7,sign=-1,family='derivative'),dict(label='derivative-1',bank=base_bank[:2]+[base_bank[2]+D('1e-7')*bank_ref,base_bank[3]],epsilon=1e-7,sign=1,family='derivative')]
 for family in ('ideal','actual_input'):
  for epsilon in [.001,.0003]:
   for sign in (-1,1):
    if family=='ideal':bank=list(base_bank);bank[2]+=D(sign)*D(str(epsilon))*bank_ref
    else:row=next(v for v in raw['FD_trajectories'] if v['direction']==2 and v['epsilon']==epsilon and v['sign']==sign);a=read(row['initial']);check(all(np.array_equal(a[n],base[n]) for n in base if n!='research_background_energy'),'actual cases fixed physical input');bank=[dec(v) for v in a['research_background_energy'][2,2]]
    cases.append(dict(label=family+'-'+str(epsilon)+'-'+str(sign),bank=bank,epsilon=epsilon,sign=sign,family=family))
 for case in cases:
  T0=[dec(v) for v in base['temp'][2,2,:,tau]];S0=[dec(v) for v in base['salt'][2,2,:,tau]];U0=[dec(v) for v in base['u'][2,2,:,tau]];V0=[dec(v) for v in base['v'][2,2,:,tau]];N0=[dec(v) for v in base['Nsqr'][2,2,:,tau]];E0=[dec(v) for v in base['tke'][2,2,:,tau]];bank=list(case['bank']);total=ZERO;maxima={n:0. for n in ['temp','salt','u','v','energy','kappa','production']};states=[]
  for step in range(37):
   result['stage']=case['label']+'-step-'+str(step+1);dt=dec(fine['dt_mom'] if step<16 else settings['dt_mom']);branch='ample' if step<2 else ('limited' if step==2 else 'empty');native=native_states[step];guess=[dec(v) for v in native['kappaM'][2,2]];scales=list(guess)
   if branch=='limited':guess.append(dec(native['research_background_factor'][2,2]))
   value=root(bank,guess,case['label']+'-'+str(step+1));total+=value['physical_work_J'];bank=list(value['background_remaining']);states.append(dict(time=str(sum((dec(fine['dt_mom'] if i<16 else settings['dt_mom']) for i in range(step+1)),ZERO)),temp=[str(v) for v in value['temp']],u=[str(v) for v in value['u']],energy=[str(v) for v in value['energy']],Nsqr=[str(v) for v in value['Nsqr']],background_remaining=[str(v) for v in bank]))
   if case['family']=='baseline':
    t=int(native['tau'])
    for name,array in [('temp',native['temp'][2,2,:,t]),('salt',native['salt'][2,2,:,t]),('u',native['u'][2,2,:,t]),('v',native['v'][2,2,:,t]),('energy',native['tke'][2,2,:,t]),('kappa',native['kappaM'][2,2]),('production',native['K_diss_v'][2,2])]:
     target=np.asarray([float(v) for v in value[name]]);maximum=float(np.max(abs(target-array)));maxima[name]=max(maxima[name],maximum);atol=1e-16 if name=='energy' else (1e-18 if name=='production' else 1e-11);rtol=1e-11 if name=='energy' else 1e-12;check(np.allclose(target,array,rtol=rtol,atol=atol),'full native baseline '+name)
   T0=list(value['temp']);S0=list(value['salt']);U0=list(value['u']);V0=list(value['v']);N0=list(value['Nsqr']);E0=list(value['energy'])
  check(states[-1]['time']=='309.37500000' or D(states[-1]['time'])==D('309.375'),'fixed full horizon');result['trajectories'].append(dict(label=case['label'],family=case['family'],epsilon=case['epsilon'],sign=case['sign'],physical_work_J_decimal=str(total),baseline_native_maximum_errors=maxima if case['family']=='baseline' else None,states=states));save()
 check(result['root_solves']==407,'all407reference steps');trajectories=result['trajectories'];base_work=D(trajectories[0]['physical_work_J_decimal']);derivative=(D(trajectories[2]['physical_work_J_decimal'])-D(trajectories[1]['physical_work_J_decimal']))/(TWO*D('1e-7'))
 before=read(raw['streamed_products'][2]['initial_tangent']);a=base;native_derivative=np.longdouble(0);rho=np.longdouble(settings['rho_0']);wv=base['area_t'][2:4,2:4,None].astype(np.longdouble)*np.asarray([float(v) for v in width],dtype=np.longdouble)
 for step,item in enumerate(raw['streamed_products'][2]['steps']):
  b=native_states[step];after=read(item['tangent']);ta,tb=int(a['tau']),int(b['tau']);mid=.5*(a['Nsqr'][2:4,2:4,:3,ta].astype(np.longdouble)+b['Nsqr'][2:4,2:4,:3,tb].astype(np.longdouble));dm=.5*(before['Nsqr'][2:4,2:4,:3,ta].astype(np.longdouble)+after['Nsqr'][2:4,2:4,:3,tb].astype(np.longdouble));ndt=np.longdouble(fine['dt_mom'] if step<16 else settings['dt_mom']);native_derivative+=rho*ndt*np.sum((after['kappaM'][2:4,2:4,:3].astype(np.longdouble)*mid+b['kappaM'][2:4,2:4,:3].astype(np.longdouble)*dm)*wv[...,:3]);before=after;a=b
 relative=abs(derivative-dec(native_derivative))/abs(derivative);check(relative<D('.002'),'full native AD original relative screen');trials=[]
 for row in trajectories[3:]:
  change=D(row['physical_work_J_decimal'])-base_work;prediction=D(row['sign'])*D(str(row['epsilon']))*derivative;trials.append(dict(family=row['family'],epsilon=row['epsilon'],sign=row['sign'],change_J_decimal=str(change),prediction_J_decimal=str(prediction),remainder_J_decimal=str(abs(change-prediction))))
 orders=[]
 for family in ('ideal','actual_input'):
  for sign in (-1,1):
   first=next(t for t in trials if t['family']==family and t['sign']==sign and t['epsilon']==.001);second=next(t for t in trials if t['family']==family and t['sign']==sign and t['epsilon']==.0003);order=(D(second['remainder_J_decimal'])/D(first['remainder_J_decimal'])).ln()/(D('.0003')/D('.001')).ln();orders.append(dict(family=family,sign=sign,order=float(order),passes_original_order=order>=D('1.8')))
 result.update(status='measured',stage='complete',reference_derivative_J_decimal=str(derivative),native_derivative_J=float(native_derivative),derivative_relative_error=float(relative),reference_trials=trials,Taylor_orders=orders,full_native_Taylor_gate_cleared=False,scope='Full37step physical-column reference for the underlying ideal maximal-fraction closure. Native bisection reserves and field rounding are not reproduced. Ideal active equality is realized as exact zero on state transfer with recorded correction below1e-55. Initial storedNsqr retained; futureNsqr evaluated at reference precision. No full150field/gauge or scheme adoption claim.',decision='Independent high-precision replay required. Native full37step gate remains failed even if mathematical reference curvature is resolved.')
try:run()
except Exception:result.update(status='failed',error=traceback.format_exc())
finally:result.update(producer=ref(__file__),specification=ref(SP),decimal_precision=getcontext().prec);save()
print(json.dumps({n:result.get(n) for n in ('status','stage','root_solves','derivative_relative_error','Taylor_orders','seconds','error')}))
if result['status']!='measured':raise SystemExit(1)
