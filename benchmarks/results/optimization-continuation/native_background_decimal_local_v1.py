"""Seventy-digit conditional reference for one coupled finite-energy mixing step."""
import ast,hashlib,json,time,traceback
from pathlib import Path
from decimal import Decimal as D,localcontext,getcontext
import decimal
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'native-background-decimal-local-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-background-decimal-local-v1.json';assert not OUT.exists();START=time.perf_counter();getcontext().prec=70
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
 kappa=x[:4];fraction=x[4];total=[kappa[i]+(background*fraction if i<3 else ZERO) for i in range(4)];temp=cn(T0,total,flux);salt=cn([v-S0[0] for v in S0],total);salt=[v+S0[0] for v in salt];newN=[g*(bt*(temp[i+1]-temp[i])-bs*(salt[i+1]-salt[i]))/d[i] for i in range(3)];newN.append(newN[-1]);mid=[(a+b)/TWO for a,b in zip(N0,newN,strict=True)];assert min(mid)>0;rate=[ck*(TWO/n).sqrt() for n in mid];gamma=[ce*(n/TWO).sqrt() for n in mid];loss=[gamma[i]+(rate[i]*mid[i] if i<3 else ZERO) for i in range(4)];u=cn(U0,kappa);v=cn(V0,kappa);um=[(a+b)/TWO for a,b in zip(U0,u,strict=True)];vm=[(a+b)/TWO for a,b in zip(V0,v,strict=True)];production=[kappa[i]*(((um[i+1]-um[i])/d[i])**2+((vm[i+1]-vm[i])/d[i])**2) for i in range(3)]+[ZERO];q=[[ZERO]*4 for _ in range(4)]
 for i in range(3):
  c=alpha*(kappa[i]+kappa[i+1])/(TWO*h[i+1]);q[i][i]-=c/width[i];q[i][i+1]+=c/width[i];q[i+1][i]+=c/width[i+1];q[i+1][i+1]-=c/width[i+1]
 matrix=[[q[i][j]-(loss[i] if i==j else ZERO) for j in range(4)] for i in range(4)];end,mean,terms=moments(E0,production,matrix);res=[(kappa[i]-rate[i]*mean[i])/scales[i] for i in range(4)]+[(dt*background*fraction*mid[2]-bank[2])/bank[2]];bgwork=[dt*background*fraction*mid[i] if i<3 else ZERO for i in range(4)];work=[dt*kappa[i]*mid[i] if i<3 else ZERO for i in range(4)];heat=[dt*gamma[i]*mean[i] for i in range(4)];transport=[dt*v for v in mv(q,mean)];balance=[E0[i]+dt*production[i]+transport[i]-end[i]-work[i]-heat[i] for i in range(4)];physical=mass*dot(work,width)
 return res,dict(kappa=kappa,fraction=fraction,temp=temp,salt=salt,u=u,v=v,Nsqr=newN,mid=mid,energy=end,mean=mean,production=production,background_remaining=[bank[i]-bgwork[i] for i in range(4)],physical_work_J=physical,maximum_physical_balance=max(abs(v) for v in balance),transport_global=dot(transport,width),terms=terms)
def root(bank,guess,label):
 result['root_solves']+=1;assert result['root_solves']<=SPEC['budget']['maximum_root_solves'];x=list(guess)
 for iteration in range(12):
  residual,value=evaluate(x,bank);result['residual_evaluations']+=1;assert result['residual_evaluations']<=2500;error=max(abs(v) for v in residual)
  if error<D('1e-48'):break
  jac=[[ZERO]*5 for _ in range(5)]
  for j in range(5):
   step=max(abs(x[j])*D('1e-24'),D('1e-30'));plus=list(x);minus=list(x);plus[j]+=step;minus[j]-=step;rp,_=evaluate(plus,bank);rm,_=evaluate(minus,bank);result['residual_evaluations']+=2
   for i in range(5):jac[i][j]=(rp[i]-rm[i])/(TWO*step)
  update=solve(jac,[-r for r in residual]);fraction=ONE
  for _ in range(20):
   candidate=[a+fraction*b for a,b in zip(x,update,strict=True)]
   if min(candidate[:4])>0 and ZERO<candidate[4]<ONE:break
   fraction/=TWO
  else:raise AssertionError('positive Newton step')
  x=candidate
 else:raise AssertionError('coupled root iteration cap')
 check(min(value['energy'])>=0 and min(value['mean'])>=0,'positive exact frozen moments');check(value['maximum_physical_balance']<D('1e-45'),'exact physical energy source transport work heat identity');check(abs(value['transport_global'])<D('1e-55'),'weighted transport conservative');check(abs(value['background_remaining'][2])<D('1e-55') and min(value['background_remaining'][:2])>0,'unique limiting interface2');result['roots'].append(dict(label=label,iterations=iteration,normalized_residual=str(error),physical_work_J_decimal=str(value['physical_work_J']),kappa=[str(v) for v in x[:4]],fraction=str(x[4]),maximum_physical_balance=str(value['maximum_physical_balance']),series_terms=value['terms']));save();return x,value

def run():
 global dt,h,d,width,mass,g,bt,bs,ck,ce,alpha,background,T0,S0,U0,V0,N0,E0,flux,scales
 checked(SPEC['producer']);raw=json.loads(checked(SPEC['native_report']).read_text());proof=json.loads(checked(SPEC['native_verification']).read_text());check(proof['status']=='verified' and proof['candidate_forward_products_admitted'] and not proof['candidate_positive_Taylor_gate_passed'],'bound native candidate and Taylor failure');settings=raw['prefix_settings'];a=read(SPEC['initial']);b=read(SPEC['endpoint']);t0,t1=int(a['tau']),int(b['tau']);result['stage']='homogeneity';save()
 for name in ['temp','salt','u','v','Nsqr','tke']:
  value=a[name][2:4,2:4,:,t0];check(np.array_equal(value,np.broadcast_to(value[0,0],value.shape)),'homogeneous incoming '+name)
 for name in ['kappaM','research_background_energy','K_diss_v']:
  value=b[name][2:4,2:4];check(np.array_equal(value,np.broadcast_to(value[0,0],value.shape)),'homogeneous endpoint '+name)
 check(np.all(a['maskT'][2:4,2:4]) and np.all(a['maskW'][2:4,2:4]) and np.all(a['salt'][2:4,2:4,:,t0]==35) and np.all(a['forc_salt_surface']==0),'fullwet constant-salt domain');constants={}
 for node in ast.parse(checked(SPEC['eos']).read_text()).body:
  if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),'frozenEOS','eval'),{},constants)
 for item in SPEC['sources']:checked(item)
 dt=dec(settings['dt_mom']);h=[dec(v) for v in a['dzt']];d=[dec(v) for v in a['dzw']];width=list(d);width[-1]/=TWO;mass=dec(settings['rho_0'])*sum(dec(v) for v in a['area_t'][2:4,2:4].ravel());g=dec(settings['grav']);bt=dec(constants['betaT']);bs=dec(constants['betaS']);ck=dec(settings['c_k']);ce=dec(settings['c_eps']);alpha=dec(settings['alpha_tke']);background=dec(2e-5);flux=dec(a['forc_temp_surface'][2,2]);T0=[dec(v) for v in a['temp'][2,2,:,t0]];S0=[dec(v) for v in a['salt'][2,2,:,t0]];U0=[dec(v) for v in a['u'][2,2,:,t0]];V0=[dec(v) for v in a['v'][2,2,:,t0]];N0=[dec(v) for v in a['Nsqr'][2,2,:,t0]];E0=[dec(v) for v in a['tke'][2,2,:,t0]];bank=[dec(v) for v in a['research_background_energy'][2,2]];guess=[dec(v) for v in b['kappaM'][2,2]]+[dec(b['research_background_factor'][2,2])];scales=guess[:4]
 # Calibrate series moments independently on diagonal and zero generators.
 fixture_old=[D('.02'),D('.03'),D('.04'),D('.05')];fixture_source=[D('.001')]*4;matrix=[[-D(i+1)/D(100) if i==j else ZERO for j in range(4)] for i in range(4)];end,mean,_=moments(fixture_old,fixture_source,matrix)
 for i in range(4):
  loss=D(i+1)/D(100);ex=(-loss*dt).exp();expected_end=fixture_old[i]*ex+fixture_source[i]*(ONE-ex)/loss;expected_mean=fixture_old[i]*(ONE-ex)/(loss*dt)+fixture_source[i]/loss*(ONE-(ONE-ex)/(loss*dt));check(abs(end[i]-expected_end)<D('1e-58') and abs(mean[i]-expected_mean)<D('1e-58'),'diagonal exact-moment calibration')
 end,mean,_=moments(fixture_old,fixture_source,[[ZERO]*4 for _ in range(4)]);check(all(end[i]==fixture_old[i]+dt*fixture_source[i] and mean[i]==fixture_old[i]+dt*fixture_source[i]/TWO for i in range(4)),'zero-generator exact moments')
 result['stage']='baseline';save();baseline_x,baseline=root(bank,guess,'baseline');comparisons=[]
 for name,array in [('temp',b['temp'][2,2,:,t1]),('salt',b['salt'][2,2,:,t1]),('u',b['u'][2,2,:,t1]),('v',b['v'][2,2,:,t1]),('energy',b['tke'][2,2,:,t1]),('kappa',b['kappaM'][2,2]),('production',b['K_diss_v'][2,2])]:
  reference=np.asarray([float(v) for v in baseline[name]]);tolerance_atol=1e-16 if name=='energy' else 1e-11;rtol=1e-11 if name=='energy' else 1e-12;okay=bool(np.allclose(reference,array,rtol=rtol,atol=tolerance_atol));comparisons.append(dict(field=name,maximum_absolute_error=float(np.max(abs(reference-array))),passed=okay));check(okay,'native baseline reference '+name)
 result['baseline_comparisons']=comparisons;check(abs(baseline_x[4]-guess[4])<D('1.2e-13'),'baseline maximal fraction original precision')
 product=raw['streamed_products'][2];before=read(product['steps'][1]['tangent']);after=read(product['steps'][2]['tangent']);check(all(np.all(v==0) for n,v in before.items() if n!='research_background_energy'),'physical input tangent zero after ample prefix');check(np.all(before['research_background_energy'][2:4,2:4,2]==primary_bank_reference),'known funding input tangent')
 mid_native=.5*(a['Nsqr'][2:4,2:4,:3,t0].astype(np.longdouble)+b['Nsqr'][2:4,2:4,:3,t1].astype(np.longdouble));dm=.5*(before['Nsqr'][2:4,2:4,:3,t0].astype(np.longdouble)+after['Nsqr'][2:4,2:4,:3,t1].astype(np.longdouble));wv=a['area_t'][2:4,2:4,None].astype(np.longdouble)*np.array([float(v) for v in width],dtype=np.longdouble);native_derivative=np.longdouble(settings['dt_mom'])*np.longdouble(settings['rho_0'])*np.sum((after['kappaM'][2:4,2:4,:3].astype(np.longdouble)*mid_native+b['kappaM'][2:4,2:4,:3].astype(np.longdouble)*dm)*wv[...,:3]);result['native_local_derivative_J']=float(native_derivative)
 result['stage']='rays';save();reference_step=D('1e-7');bank_reference=dec(primary_bank_reference);work={}
 for sign in (-1,1):
  perturbed=list(bank);perturbed[2]+=D(sign)*reference_step*bank_reference;_,value=root(perturbed,baseline_x,'derivative-'+str(sign));work[sign]=value['physical_work_J']
 derivative=(work[1]-work[-1])/(TWO*reference_step);relative=abs(derivative-dec(native_derivative))/abs(derivative);check(relative<D('.002'),'native local derivative original relative screen');result['reference_derivative_J_decimal']=str(derivative);result['derivative_relative_error']=float(relative);trials=[]
 for family in ('ideal','actual_input'):
  for ray in SPEC['rays']:
   epsilon=D(str(ray['epsilon']));sign=ray['sign'];perturbed=list(bank)
   if family=='ideal':perturbed[2]+=D(sign)*epsilon*bank_reference
   else:
    actual=read(ray['initial']);ta=int(actual['tau']);check(all(np.array_equal(actual[n][2:4,2:4,:,ta],a[n][2:4,2:4,:,t0]) for n in ['temp','salt','u','v','tke','Nsqr']),'actual rays fixed physical input');perturbed=[dec(v) for v in actual['research_background_energy'][2,2]]
   _,value=root(perturbed,baseline_x,family+'-'+str(ray['epsilon'])+'-'+str(sign));change=value['physical_work_J']-baseline['physical_work_J'];pred=D(sign)*epsilon*derivative;remainder=abs(change-pred);trials.append(dict(family=family,epsilon=ray['epsilon'],sign=sign,change_J_decimal=str(change),prediction_J_decimal=str(pred),remainder_J_decimal=str(remainder)))
 orders=[]
 for family in ('ideal','actual_input'):
  for sign in (-1,1):
   first=next(v for v in trials if v['family']==family and v['sign']==sign and v['epsilon']==.001);second=next(v for v in trials if v['family']==family and v['sign']==sign and v['epsilon']==.0003);order=(D(second['remainder_J_decimal'])/D(first['remainder_J_decimal'])).ln()/(D('.0003')/D('.001')).ln();orders.append(dict(family=family,sign=sign,order=float(order),passes_original_order=order>=D('1.8')))
 result.update(status='measured',stage='complete',reference_trials=trials,Taylor_orders=orders,reference_baseline= {name:([str(v) for v in value] if isinstance(value,list) else str(value)) for name,value in baseline.items()},scope='Conditional one-step mathematical closure at fixed native input Nsqr and physical state. Ideal root and70digit arithmetic; native finite bisection/rounding errors are not reproduced. Original full37step native Taylor failure remains.',decision='Independent saved-data/reference validation required before any claim. Passing local high-precision Taylor cannot clear the native full-window gate.')
checked(SPEC['producer']);primary_bank_reference=float(SPEC['background_reference'])
try:run()
except Exception:result.update(status='failed',error=traceback.format_exc())
finally:result.update(producer=ref(__file__),specification=ref(SP),decimal_precision=getcontext().prec,decimal_library=decimal.__libmpdec_version__);save()
print(json.dumps({n:result.get(n) for n in ('status','stage','root_solves','derivative_relative_error','Taylor_orders','seconds','error')}))
if result['status']!='measured':raise SystemExit(1)
