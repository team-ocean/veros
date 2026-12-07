"""Independent implicit sensitivity of the capped64cellphysical-work reference."""
from pathlib import Path
import ast,hashlib,json,time,traceback
import numpy as np
from capped_tke_coupled_moments_cs_v1 import conditional
from capped_tke_coupled_moments_v1 import conditional as original_conditional
B=Path(__file__).resolve().parent;SP=B/'background-capped-reference-sensitivity-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'background-capped-reference-sensitivity-v2.json';STORE=B/'background-capped-reference-sensitivity-v2-arrays';assert not OUT.exists() and not STORE.exists();STORE.mkdir();START=time.perf_counter();L=np.longdouble
result=dict(status='running',stage='admission',checks=0,native_steps=0,AD_calls=0,local_roots=0,moment_solves=0,FD=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():
 result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n')
def check(okay,name):result['checks']+=1;save();assert bool(okay),name

def arrays(name,**values):
 p=STORE/(name+'.npz');assert not p.exists();np.savez_compressed(p,**values);return ref(p)
def moments(data,s,k,limits,method='DOP853'):
 result['moment_solves']+=1;assert result['moment_solves']<=SPEC['budget']['maximum_moment_solves'],'moment solve cap';return conditional(data,s,k,cn,limits,method)
def work(k,v,data,s):return s['rho_0']*s['dt_mom']*np.sum(k[:,:3]*v['nmid'][:,:3]*data['volume'][:,:3])

def circulation_direction(data,s):
 # Original horizontally uniform tracers/base flow have zero advection; the imposed mode is linear in lambda.
 u=data['u_mode'];h=data['h'];width=data['width'];nx=data['nx'];dx=data['dx'];uw=np.zeros_like(u);uw[:,:3]=.5*(u[:,1:]*h[1:]+u[:,:3]*h[:3])/width[:3];uw[:,0]+=.5*u[:,0]*h[0]/width[0];uw[:,-1]=.5*u[:,-1]*h[-1]/width[-1];ww=np.cumsum(-width*(uw-np.roll(uw,1,axis=0))/dx,axis=1)
 real_uw=np.zeros_like(u);old=data['u'];real_uw[:,:3]=.5*(old[:,1:]*h[1:]+old[:,:3]*h[:3])/width[:3];real_uw[:,0]+=.5*old[:,0]*h[0]/width[0];real_uw[:,-1]=.5*old[:,-1]*h[-1]/width[-1];real_ww=np.cumsum(-width*(real_uw-np.roll(real_uw,1,axis=0))/dx,axis=1)
 q=np.zeros((nx*4,nx*4));volume=data['volume'].ravel()
 def face(left,right,speed,derivative,area):
  check(speed!=0 or derivative==0,'zero-speed face has zero circulation derivative')
  donor,receiver=(left,right) if speed>=0 else (right,left);amount=(derivative if speed>=0 else -derivative)*area;q[donor,donor]-=amount/volume[donor];q[receiver,donor]+=amount/volume[receiver]
 for i in range(nx):
  for k in range(4):face(i*4+k,((i+1)%nx)*4+k,real_uw[i,k],uw[i,k],data['cross']*width[k])
  for k in range(3):face(i*4+k,i*4+k+1,real_ww[i,k],ww[i,k],dx*data['cross'])
 check(np.max(abs(volume@q))<=500*np.finfo(float).eps*np.max(volume@abs(q)),'directional conservative transport')
 return dict(u=u,up=q,pre={name:s['dt_mom']*(1.5+s['AB_eps'])*data['advection'][name] for name in ('temp','salt')})
def complex_control(data,direction,step):
 point=dict(data);point['u']=data['u']+1j*step*direction['u'];point['up']=data['up']+1j*step*direction['up'];point['pre']={n:data['pre'][n]+1j*step*direction['pre'][n] for n in ('temp','salt')};dn=s['grav']*(1.67e-4*np.diff(direction['pre']['temp'],axis=1)-.78e-3*np.diff(direction['pre']['salt'],axis=1))/data['d'][:3];point['npre']=data['npre']+1j*step*np.concatenate((dn,dn[:,-1:]),axis=1);return point

try:
 checked(SPEC['producer']);checked(SPEC['primitive']);checked(SPEC['original_primitive']);parent=json.loads(checked(SPEC['parent']).read_text());check(parent['status']=='verified' and parent['capped_spatial_screen_passed'],'capped physical/spatial prerequisite')
 source_spec=json.loads(checked(parent['specification']).read_text());coarse=json.loads(checked(source_spec['coarse_reference']).read_text());coarse_spec=json.loads(checked(coarse['specification']).read_text());native=json.loads(checked(coarse_spec['parent']).read_text());spatial=json.loads(checked(coarse_spec['spatial_reference']).read_text());primary=json.loads(checked(spatial['specification']).read_text());cap=json.loads(checked(coarse_spec['cap_reference']).read_text());s=native['settings'];crit=primary['physical_criteria'];a=read(native['cases'][0]['initial']);base=read(primary['unperturbed_initial']);limits=np.array(cap['geometric_length_limits_m']);CONSTANTS=dict(zt=a['zt'])
 for item,names in [(primary['cn_helper'],{'cn'}),(coarse_spec['spatial_helper'],{'stratification','fixture'}),(SPEC['physical_oracle'],{'physical'})]:
  source=checked(item);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
 transform=json.loads(checked(SPEC['source_change']).read_text());text=checked(transform['variant']).read_text()
 for edit in reversed(transform['changes']):check(text.count(edit['variant'])==1,'one explicit complex extension');text=text.replace(edit['variant'],edit['original'])
 check(text==checked(transform['original']).read_text(),'all other physical moment equations retained')
 row=parent['solutions'][0];k=np.array(row['viscosity']);data=fixture(a,base,64,1.,s);v=moments(data,s,k,limits);old=original_conditional(data,s,k,cn,limits)
 check(all(np.allclose(v[n],old[n],rtol=1e-11,atol=1e-16) for n in ('end','mean','target','heat','temp','salt','u','production','nmid')),'complex extension unchanged at real point');physical(data,s,k,v,crit,limits);baseline=float(work(k,v,data,s));check(abs(baseline-row['mixing_work_J'])<=.01,'frozen baseline work reproduction')
 result['baseline']=arrays('baseline',coefficient=k,energy=data['energy'],incoming_u=data['u'],pre_temp=data['pre']['temp'],pre_salt=data['pre']['salt'],operator=data['up'],limits=limits,**{n:v[n] for n in ('end','mean','target','heat','temp','salt','u','production','nmid','transport')});h=SPEC['complex_step'];count=k.size;jac=np.zeros((count,count));wk=np.zeros(count);result.update(stage='coefficient-Jacobian');save()
 retained=json.loads(checked(SPEC['retained']).read_text());checked(retained['producer']);check(retained['status']=='failed' and len(retained['FD'])==4 and 'physical-work FDcriteria' in retained['error'],'retained failed control derivative and four ordinary trials')
 saved=read(retained['baseline']);check(np.array_equal(saved['coefficient'],k) and np.allclose(saved['nmid'],v['nmid'],rtol=1e-11,atol=1e-16),'unchanged complete coefficient-Jacobian input')
 derivatives=read(retained['reference_derivative']);jac=derivatives['moment_coefficient_Jacobian'];wk=derivatives['objective_coefficient_partial'];check(jac.shape==(count,count) and wk.shape==(count,) and np.isfinite(jac).all() and np.isfinite(wk).all(),'reuse unaffected256coefficient columns')
 result['reused_coefficient_Jacobian']=retained['reference_derivative'];save()
 direction=circulation_direction(data,s);point=complex_control(data,direction,h);partial=moments(point,s,k,limits);right=partial['target'].imag.ravel()/h;wl=work(k,partial,data,s).imag/h;matrix=np.eye(count)-jac;dk=np.linalg.solve(matrix,right).reshape(k.shape);adjoint=np.linalg.solve(matrix.T,wk);forward=wl+wk@dk.ravel();reverse=wl+adjoint@right;total=moments(point,s,k+1j*h*dk,limits);gradient=work(k+1j*h*dk,total,data,s).imag/h
 check(np.isclose(forward,reverse,rtol=SPEC['criteria']['transpose_rtol'],atol=SPEC['criteria']['transpose_atol']) and np.isclose(gradient,forward,rtol=SPEC['criteria']['transpose_rtol'],atol=SPEC['criteria']['transpose_atol']),'reference implicit/direct/adjoint scalar contraction')
 check(np.allclose(dk,total['target'].imag/h,rtol=SPEC['criteria']['FD_relative'],atol=SPEC['criteria']['FD_absolute']),'total implicit viscosity derivative equation')
 rho=L(s['rho_0']);dt=L(s['dt_mom']);volume=data['volume'].astype(L);source=rho*dt*np.sum(total['production'].imag.astype(L)/L(h)*volume);heat=rho*dt*np.sum(total['heat'].imag.astype(L)/L(h)*volume);endpoint=rho*np.sum(total['end'].imag.astype(L)/L(h)*volume);closure=source-heat-endpoint-L(gradient)
 scale=rho*np.sum((abs(total['end'].imag.astype(L)/L(h))+dt*(abs(total['production'].imag.astype(L)/L(h))+abs(total['heat'].imag.astype(L)/L(h))+abs(((k+1j*h*dk)*total['nmid']).imag.astype(L)/L(h))))*volume)
 check(abs(closure)<=500*np.finfo(float).eps*(scale+1),'directional physical source/work/heat energy identity')
 result['reference_derivative']=arrays('derivative',moment_coefficient_Jacobian=jac,implicit_matrix=matrix,partial_control=right,coefficient_tangent=dk,objective_coefficient_partial=wk,objective_adjoint=adjoint,**{n:total[n].imag/h for n in ('end','mean','target','heat','temp','salt','u','production','nmid')});result.update(stage='ordinary-perturbations');save();cases={};trials=[]
 for epsilon in SPEC['FD_scales']:
  for sign in (-1,1):
   control=1+sign*epsilon;current=fixture(a,base,64,control,s)
   archived=next(q for q in retained['FD'] if q['epsilon']==epsilon and q['sign']==sign);coefficient=read(archived['coefficient'])['coefficient'];value=moments(current,s,coefficient,limits);reused=True
   check(abs(float(work(coefficient,value,current,s))-archived['mixing_work_J'])<=.01,'same saved ordinary root/work after control derivative repair')
   summary=physical(current,s,coefficient,value,crit,limits);independent=moments(current,s,coefficient,limits,method='RK45');check(all(np.allclose(value[n],independent[n],rtol=1e-11,atol=1e-16) for n in ('end','mean','target','heat')),'independent perturbed nonlinear moments')
   alternate=float(work(independent['target'],independent,current,s));actual_work=float(work(coefficient,value,current,s));check(abs(actual_work-alternate)<=.01,'ordinary perturbation independent work .01Jbudget');cases[(epsilon,sign)]=(coefficient,actual_work);change=L(actual_work)-L(baseline);pred=L(sign)*L(str(epsilon))*L(gradient);entry=dict(epsilon=epsilon,sign=sign,control=control,coefficient=arrays('coefficient-'+str(epsilon)+'-'+str(sign),coefficient=coefficient),reused_root=reused,mixing_work_J=actual_work,physical_work_change_J=float(change),predicted_change_J=float(pred),remainder_J=float(abs(change-pred)),prediction_error_fraction=float(abs(change-pred)/abs(pred)),root_residual=summary['root_residual']);result['FD'].append(entry);trials.append(entry);save()
 errors=[]
 for epsilon in SPEC['FD_scales']:
  plus,minus=cases[(epsilon,1)],cases[(epsilon,-1)];fd=(plus[0]-minus[0])/(2*epsilon);work_fd=(L(plus[1])-L(minus[1]))/(2*L(str(epsilon)));coefficient_error=float(np.linalg.norm(fd-dk));coefficient_bound=SPEC['criteria']['FD_absolute']+SPEC['criteria']['FD_relative']*float(np.linalg.norm(dk));objective_error=float(abs(work_fd-L(gradient)));objective_bound=SPEC['criteria']['FD_absolute']+SPEC['criteria']['FD_relative']*abs(gradient);check(coefficient_error<=coefficient_bound and objective_error<=objective_bound,'original relative/absolute viscosity and physical-work FDcriteria');errors.append(dict(epsilon=epsilon,coefficient_error_to_tolerance=coefficient_error/coefficient_bound,work_error_to_tolerance=objective_error/objective_bound))
 orders=[]
 for sign in (-1,1):
  pair=[next(q for q in trials if q['epsilon']==e and q['sign']==sign) for e in SPEC['FD_scales']];order=float(np.log(pair[1]['remainder_J']/pair[0]['remainder_J'])/np.log(SPEC['FD_scales'][1]/SPEC['FD_scales'][0]));orders.append(dict(sign=sign,order=order,passed=order>=SPEC['finite_criteria']['minimum_Taylor_order']))
 admitted=all(q['passed'] for q in orders) and next(q for q in trials if q['epsilon']==.001 and q['sign']==1)['prediction_error_fraction']<=SPEC['finite_criteria']['maximum_prediction_error_fraction'];check(result['local_roots']==0,'all four original ordinary roots reused without new solves')
 result.update(status='verified',reference_sensitivity_admitted=bool(admitted),physical_work_derivative_J=float(gradient),reference_forward_gradient_J=float(forward),reference_adjoint_gradient_J=float(reverse),directional_energy_residual_J=float(closure),FD_errors=errors,Taylor_orders=orders,original_native_derivative_gate_cleared=False,decision='Implicit capped-reference physical-work sensitivity passes original radii/FD/Taylor/useful-prediction criteria; it is an independent target for native implementation.' if admitted else 'Capped-reference derivative evidence retained; original scalar finite-response criterion fails. Stop before native implementation.',scope='Reference64celloneinterval,circulation-only mean-viscosity/work sensitivity. Complex extension preserves physical real branches; fullrootJacobian,independent actual nonlinear signed roots and scalar root-adjoint contraction. No automatic differentiation,native model,full-state observers/adjoint/replay,time or physical-adoption support claim.')
except Exception:result.update(status='failed',error=traceback.format_exc())
finally:save();result.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({n:result.get(n) for n in ('status','stage','local_roots','moment_solves','reference_sensitivity_admitted','physical_work_derivative_J','Taylor_orders','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
