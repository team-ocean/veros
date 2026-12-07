"""Independent frozen-moment decomposition of saved directional errors."""
import ast,hashlib,json,time,traceback
from decimal import Decimal as D,localcontext
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'native-background-precision-inputs-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'native-background-precision-inputs-v1.json';assert not OUT.exists();START=time.perf_counter()
result=dict(status='running',rows=[],native_steps=0,AD_calls=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item;return Path(item['path'])
def load(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
nodes=[n for n in ast.parse(checked(S['decimal_helper']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('dec','multiply','exponential')];assert len(nodes)==3;exec(compile(ast.Module(body=nodes,type_ignores=[]),'frozen-decimal-helper','exec'))
def add(a,b):return [[x+y for x,y in zip(u,v)] for u,v in zip(a,b)]
def frechet(g,dg,digits):
 result['analytic_exponential_derivatives']=result.get('analytic_exponential_derivatives',0)+1
 n=len(g);norm=max(sum(abs(x) for x in row) for row in g);scaling=0
 while norm>D('.25'):norm/=2;scaling+=1
 factor=D(2)**scaling;a=[[v/factor for v in row] for row in g];da=[[v/factor for v in row] for row in dg]
 term=[[D(i==j) for j in range(n)] for i in range(n)];dterm=[[D(0) for j in range(n)] for i in range(n)];total=[r[:] for r in term];dtotal=[r[:] for r in dterm]
 for count in range(1,200):
  dterm=[[v/count for v in row] for row in add(multiply(dterm,a),multiply(term,da))]
  term=[[v/count for v in row] for row in multiply(term,a)];total=add(total,term);dtotal=add(dtotal,dterm)
  if max(abs(v) for row in term+dterm for v in row)<D(10)**(-digits+8):break
 else:raise AssertionError('Frechet convergence')
 for _ in range(scaling):dtotal=add(multiply(dtotal,total),multiply(total,dtotal));total=multiply(total,total)
 return total,dtotal

def qmatrix(k,h,w,alpha):
 q=[[D(0) for _ in range(4)] for _ in range(4)]
 for z in range(3):
  c=alpha*(k[z]+k[z+1])/(2*h[z+1]);q[z][z]-=c/w[z];q[z][z+1]+=c/w[z];q[z+1][z]+=c/w[z+1];q[z+1][z+1]-=c/w[z+1]
 return q

def analyze(a,b,da,db,plus,minus,epsilon,settings,i,j,digits):
 with localcontext() as c:
  c.prec=digits;t0=int(a['tau']);t1=int(b['tau']);dt=dec(settings['dt_mom']);h=list(map(dec,a['dzt']));w=list(map(dec,a['dzw']));w[-1]/=2
  def errors(name,which,slot=None):
   key=(i,j,slice(None)) if slot is None else (i,j,slice(None),slot)
   return [(dec(x)-dec(y))/(2*dec(epsilon))-dec(z) for x,y,z in zip(plus[which][name][key],minus[which][name][key],(da if which==0 else db)['c3__'+name][key])]
  ein=list(map(dec,a['tke'][i,j,:,t0]));de=errors('tke',0,t0);dp=errors('K_diss_v',1);dk=errors('kappaM',1)
  n=[(dec(a['Nsqr'][i,j,z,t0])+dec(b['Nsqr'][i,j,z,t1]))/2 for z in range(4)]
  dn0=errors('Nsqr',0,t0);dn1=errors('Nsqr',1,t1);dn=[(x+y)/2 for x,y in zip(dn0,dn1)]
  loss=[dec(settings['c_eps'])*(x/2).sqrt()+(dec(settings['c_k'])*(2*x).sqrt() if z<3 else 0) for z,x in enumerate(n)];dl=[v*dv/(2*x) for v,dv,x in zip(loss,dn,n)]
  q=qmatrix(list(map(dec,b['kappaM'][i,j])),h,w,dec(settings['alpha_tke']));dq=qmatrix(dk,h,w,dec(settings['alpha_tke']))
  g=[[D(0) for _ in range(5)] for _ in range(5)]
  for z in range(4):
   for v in range(4):g[z][v]=dt*(q[z][v]-(loss[z] if z==v else 0))
   g[z][4]=dt*dec(b['K_diss_v'][i,j,z])
  prop=exponential(g,digits);parts=dict(incoming_TKE=[sum((prop[z][v]*de[v] for v in range(4)),D(0)) for z in range(4)])
  for name in ('stratification_loss','viscosity_transport','shear_production'):
   dg=[[D(0) for _ in range(5)] for _ in range(5)]
   for z in range(4):
    if name=='stratification_loss':dg[z][z]=-dt*dl[z]
    elif name=='shear_production':dg[z][4]=dt*dp[z]
    else:
     for v in range(4):dg[z][v]=dt*dq[z][v]
   _,dprop=frechet(g,dg,digits);parts[name]=[sum((dprop[z][v]*ein[v] for v in range(4)),dprop[z][4]) for z in range(4)]
   if digits==50:
    dh=D('.001');finite=[]
    for sign in (1,-1):
     shifted=[[g[z][v]+sign*dh*dg[z][v] for v in range(5)] for z in range(5)];shift=exponential(shifted,digits)
     finite.append([sum((shift[z][v]*ein[v] for v in range(4)),shift[z][4]) for z in range(4)])
    assert max(abs((x-y)/(2*dh)-target) for x,y,target in zip(*finite,parts[name]))<D('1e-28'),'independent Decimal local finite derivative'
    result['local_finite_derivative_checks']=result.get('local_finite_derivative_checks',0)+1
  actual=errors('tke',1,t1)
  return parts,actual

try:
 local=json.loads(checked(S['local_proof']).read_text());assert local['status']=='verified' and not any(r['terminal_arithmetic_explains_90percent'] for r in local['rows'])
 proof=json.loads(checked(local['parent']).read_text());raw=json.loads(checked(proof['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text())
 phy=json.loads(checked(primary['physics_verification']).read_text());assert phy['status']=='verified';phyraw=json.loads(checked(phy['parent']).read_text());base=[json.loads(x) for x in checked(phyraw['levels'][0]['journal']).read_text().splitlines()]
 for epsilon in S['epsilon']:
  sample=next(r for r in raw['FD'] if r['control']==3 and r['epsilon']==epsilon);journals=[[json.loads(x) for x in checked(r['journal']).read_text().splitlines()] for r in sample['responses']]
  for step in S['steps']:
   a=load(base[step-1]['input']);b=load(base[step-1]['endpoint']);da=load(raw['baseline_tangents'][step-2]['arrays']);db=load(raw['baseline_tangents'][step-1]['arrays'])
   plus=[load(journals[0][step-1][k]) for k in ('input','endpoint')];minus=[load(journals[1][step-1][k]) for k in ('input','endpoint')]
   pieces={};observed=[];precision_error=D(0)
   for i in range(2,4):
    for j in range(2,4):
     low,actual=analyze(a,b,da,db,plus,minus,epsilon,raw['settings'],i,j,50);high,_=analyze(a,b,da,db,plus,minus,epsilon,raw['settings'],i,j,70)
     for name,values in high.items():
      precision_error=max(precision_error,max(abs(x-y) for x,y in zip(values,low[name])));pieces.setdefault(name,[]).extend(float(x/D('1e-6')) for x in values)
     observed.extend(float(x/D('1e-6')) for x in actual)
   assert precision_error<D('1e-40');observed=np.array(observed);predicted=sum(np.array(v) for v in pieces.values());norm=float(np.linalg.norm(observed));residual=float(np.linalg.norm(predicted-observed))
   result['rows'].append(dict(step=step,epsilon=epsilon,observed_direction_error=observed.tolist(),contributions=pieces,contribution_norms={k:float(np.linalg.norm(v)) for k,v in pieces.items()},reconstruction_relative_residual=residual/norm,reconstruction_within_onepercent=residual<=.01*norm,precision_convergence_max_abs=str(precision_error)))
 result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=S['local_proof'],scope='Independent analytic Decimal derivative of the exponential series and squaring, evaluated on saved inputs. Decomposes conditional one-step output error into incomingTKE, midpointstratification loss, currentviscosity transport and production. Does not determine a unique upstream arithmetic cause or clear original hour gate.')
except Exception as e:result.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result.get(k) for k in ('status','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
