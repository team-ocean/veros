"""High-precision saved-pair attribution of weak physical-TKE differences."""
import hashlib,json,time,traceback
from decimal import Decimal as D,localcontext
from pathlib import Path
import numpy as np
from native_wbank_spectral_audit_v1 import spectral_reference
B=Path(__file__).resolve().parent;SP=B/'native-background-precision-local-v1-specification.json'
S=json.loads(SP.read_text());OUT=B/'native-background-precision-local-v1.json';assert not OUT.exists()
START=time.perf_counter();result=dict(status='running',rows=[],new_model_steps=0,AD_calls=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(r):
 assert ref(r['path'])==r;return Path(r['path'])
def load(r):
 with np.load(checked(r),allow_pickle=False) as z:return {k:z[k] for k in z.files}
def dec(x):return D.from_float(float(x))
def multiply(a,b):return [[sum((a[i][k]*b[k][j] for k in range(len(a))),D(0)) for j in range(len(a))] for i in range(len(a))]
def exponential(a,digits):
 n=len(a);norm=max(sum(abs(x) for x in row) for row in a);s=0
 while norm>D('.25'):norm/=2;s+=1
 a=[[x/D(2)**s for x in row] for row in a];term=[[D(i==j) for j in range(n)] for i in range(n)];total=[row[:] for row in term]
 for count in range(1,200):
  term=[[x/count for x in row] for row in multiply(term,a)]
  total=[[total[i][j]+term[i][j] for j in range(n)] for i in range(n)]
  if max(abs(x) for row in term for x in row)<D(10)**(-digits+8):break
 else:raise AssertionError('Taylor convergence')
 for _ in range(s):total=multiply(total,total)
 return total

def reconstruct(a,b,settings,i,j,digits):
 with localcontext() as context:
  context.prec=digits;t0=int(a['tau']);t1=int(b['tau'])
  h=list(map(dec,a['dzt']));w=list(map(dec,a['dzw']));w[-1]/=2;k=list(map(dec,b['kappaM'][i,j]));dt=dec(settings['dt_mom'])
  n=[(dec(a['Nsqr'][i,j,z,t0])+dec(b['Nsqr'][i,j,z,t1]))/2 for z in range(4)]
  loss=[dec(settings['c_eps'])*(x/2).sqrt()+(dec(settings['c_k'])*(2/x).sqrt()*x if z<3 else 0) for z,x in enumerate(n)]
  q=[[D(0) for _ in range(4)] for _ in range(4)]
  for z in range(3):
   c=dec(settings['alpha_tke'])*(k[z]+k[z+1])/(2*h[z+1]);q[z][z]-=c/w[z];q[z][z+1]+=c/w[z];q[z+1][z]+=c/w[z+1];q[z+1][z+1]-=c/w[z+1]
  production=list(map(dec,b['K_diss_v'][i,j]));energy=list(map(dec,a['tke'][i,j,:,t0]))
  generator=[[D(0) for _ in range(5)] for _ in range(5)]
  for z in range(4):
   for v in range(4):generator[z][v]=dt*(q[z][v]-(loss[z] if z==v else 0))
   generator[z][4]=dt*production[z]
  prop=exponential(generator,digits);endpoint=[sum((prop[z][v]*energy[v] for v in range(4)),prop[z][4]) for z in range(4)]
  if digits==S['precisions'][0]:
   oracle=spectral_reference(np.array(energy,dtype=np.longdouble),np.array(production,dtype=np.longdouble),np.array(loss,dtype=np.longdouble),np.array(q,dtype=np.longdouble),np.longdouble(str(dt)),np.array(w,dtype=np.longdouble)).y[:4,-1]
   assert np.allclose(np.array(endpoint,dtype=np.longdouble),oracle,rtol=1e-11,atol=1e-16)
  return endpoint

try:
 proof=json.loads(checked(S['parent_verification']).read_text());assert proof['status']=='verified' and not proof['complete_hour_derivative_gate_passes']
 raw=json.loads(checked(proof['parent']).read_text());settings=raw['settings'];checked(S['primitive']);checked(S['spectral_oracle'])
 for epsilon in S['epsilon']:
  sample=next(r for r in raw['FD'] if r['control']==3 and r['epsilon']==epsilon)
  journals=[[json.loads(line) for line in checked(r['journal']).read_text().splitlines()] for r in sample['responses']]
  for step in S['steps']:
   stored=[];corrected=[];precision_error=D(0);references=[]
   for rows in journals:
    row=rows[step-1];a=load(row['input']);b=load(row['endpoint']);t=int(b['tau']);assert len(a)==len(b)==150
    references.extend([row['input'],row['endpoint']]);assert int(b['itt'])==step
    observed=b['tke'][2:4,2:4,:,t];stored.append(observed)
    columns=[]
    for i in range(2,4):
     for j in range(2,4):
      low=reconstruct(a,b,settings,i,j,S['precisions'][0]);high=reconstruct(a,b,settings,i,j,S['precisions'][1])
      precision_error=max(precision_error,max(abs(x-y) for x,y in zip(low,high)));columns.extend(high)
    corrected.append(columns)
   assert precision_error<D('1e-40')
   tangent=load(raw['baseline_tangents'][step-1]['arrays'])['c3__tke'][2:4,2:4,:,t].reshape(-1)/1e-6
   ordinary=(stored[0].reshape(-1)/1e-6-stored[1].reshape(-1)/1e-6)/(2*epsilon)
   with localcontext() as context:
    context.prec=80
    native_exact=np.array([float((dec(x)-dec(y))/(2*dec(epsilon)*D('1e-6'))) for x,y in zip(stored[0].flat,stored[1].flat)])
    precise=np.array([float((x-y)/(2*dec(epsilon)*D('1e-6'))) for x,y in zip(*corrected)])
   old=next(r for r in proof['FD'] if r['control']==3 and r['epsilon']==epsilon)['daily'][step-1]
   assert np.isclose(np.linalg.norm(ordinary-tangent),old['errors'][2],rtol=.005,atol=1e-8),'original numerical decision replay'
   error=float(np.linalg.norm(ordinary-tangent));replacement_error=float(np.linalg.norm(precise-tangent));budget=1e-8+.002*float(np.linalg.norm(tangent))
   result['rows'].append(dict(step=step,epsilon=epsilon,original_error=error,exact_stored_difference_error=float(np.linalg.norm(native_exact-tangent)),highprecision_replacement_error=replacement_error,highprecision_correction_norm=float(np.linalg.norm(precise-ordinary)),remaining_error_fraction=replacement_error/error,terminal_arithmetic_explains_90percent=replacement_error<=.1*error,original_budget=budget,precision_convergence_max_abs=str(precision_error),inputs=references))
 result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=S['parent_verification'],decision='Repair final frozen moment arithmetic only if the selected corrections remove at least90percent of the original discrepancy. Otherwise the discrepancy is inherited through incoming state/coefficient/source data or the tangent, requiring upstream attribution. Original hour gate stays failed.',scope='Independent50/70digit Decimal5x5scaling/Taylor/squaring exponential with frozen saved incoming energy, measured production/coefficient and arithmetic-reconstructed loss. Spectral endpoint crosscheck. Not a replay or repair of the coupled native map; no new native/ADcalls.')
except Exception as e:result.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result.get(k) for k in ('status','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
