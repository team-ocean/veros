"""Independent face-flux residual and Decimal dense-system reconstruction."""
import ast,hashlib,json
from decimal import Decimal,localcontext
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(x):
 assert ref(x['path'])['sha256']==x['sha256'];return Path(x['path'])
p=ROOT/'tracer-increment-preflight-v2-cpu/result.json';r=json.loads(p.read_text());assert r['status']=='measured' and r['precision_admission'];checked(r['producer']);spec=json.loads(checked(r['specification']).read_text());checked(spec['override']);assert r['override']['helper']==spec['override'];assert all(x['passed'] for x in r['checks'])
for candidate in r['override']['candidates']:
 original=next(x for x in ast.parse(checked(candidate['original']).read_text()).body if isinstance(x,ast.FunctionDef) and x.name==candidate['function']);variant=ast.parse(checked(candidate['variant']).read_text()).body[0]
 for index in candidate['changed_statement_indices']:variant.body[index]=original.body[index]
 assert ast.dump(variant)==ast.dump(original)
def dense_decimal(old,kappa,h,distance,wet,surface,dt,column):
 with localcontext() as ctx:
  ctx.prec=70;D=lambda x:Decimal.from_float(float(x));x,y=column;ids=np.flatnonzero(wet[x,y]);n=len(ids);matrix=[[Decimal(int(i==j)) for j in range(n)] for i in range(n)];rhs=[D(old[x,y,k]) for k in ids]
  for i in range(n-1):
   k=ids[i];assert ids[i+1]==k+1;flux=D(dt)*D(kappa[x,y,k])/D(distance[k]);a=flux/D(h[x,y,k]);b=flux/D(h[x,y,k+1]);matrix[i][i]+=a;matrix[i][i+1]-=a;matrix[i+1][i+1]+=b;matrix[i+1][i]-=b
  if n and ids[-1]==old.shape[-1]-1:rhs[-1]+=D(dt)*D(surface[x,y])/D(h[x,y,-1])
  for i in range(n):
   pivot=max(range(i,n),key=lambda j:abs(matrix[j][i]));matrix[i],matrix[pivot]=matrix[pivot],matrix[i];rhs[i],rhs[pivot]=rhs[pivot],rhs[i]
   for j in range(i+1,n):
    factor=matrix[j][i]/matrix[i][i]
    for k in range(i,n):matrix[j][k]-=factor*matrix[i][k]
    rhs[j]-=factor*rhs[i]
  solution=[Decimal(0)]*n
  for i in range(n-1,-1,-1):solution[i]=(rhs[i]-sum(matrix[i][j]*solution[j] for j in range(i+1,n)))/matrix[i][i]
  return dict(zip(ids,solution))
def flux_residual(v,old,kappa,h,distance,wet,surface,dt):
 v=np.asarray(v,dtype=np.longdouble);flow=np.longdouble(dt)*kappa.astype(np.longdouble)[...,:-1]*(v[...,1:]-v[...,:-1])/distance.astype(np.longdouble)[:-1];flow*=wet[...,:-1]&wet[...,1:];change=np.zeros_like(v);change[...,:-1]+=flow/h[...,:-1];change[...,1:]-=flow/h[...,1:];change[...,-1]+=np.longdouble(dt)*surface.astype(np.longdouble)/h[...,-1];return np.where(wet,v-old.astype(np.longdouble)-change,0)
rows=[];decimal_checks=0;max_reference_error=0.;max_ref_residual=0.
for row in r['cases']:
 with np.load(checked(row['arrays'])) as a:
  wet=a['wet'];h=a['thickness'].astype(np.longdouble);kappa=a['kappa'];distance=a['distance'];dt=float(a['dt']);metrics={}
  for name in ('temp','salt'):
   old=a[name+'_old'];reference=a[name+'_reference'];orig=a[name+'_original'];new=a[name+'_candidate'];surface=a[name+'_surface'];eo=(orig.astype(np.longdouble)-reference)[wet];en=(new.astype(np.longdouble)-reference)[wet]
   original_rms=float(np.sqrt(np.mean(eo**2)));candidate_rms=float(np.sqrt(np.mean(en**2)));assert original_rms==row['metrics'][name]['original_RMS_error'] and candidate_rms==row['metrics'][name]['candidate_RMS_error'];assert np.array_equal(new[~wet],old[~wet])
   if row['label']=='constant':assert np.array_equal(new,old)
   if row['label']=='near_constant':assert candidate_rms<=original_rms/2
   residual=float(np.max(abs(flux_residual(reference,old,kappa,h,distance,wet,surface,dt))));max_ref_residual=max(max_ref_residual,residual);assert residual<1e-13
   selected=[]
   for error in (abs(orig.astype(np.longdouble)-reference),abs(new.astype(np.longdouble)-reference)):
    index=np.unravel_index(np.argmax(np.where(wet,error,-1)),wet.shape);selected.append(index[:2])
   for column in sorted(set(selected)):
    exact=dense_decimal(old,kappa,h,distance,wet,surface,dt,column)
    for k,value in exact.items():
     error=float(abs(value-Decimal(str(reference[column+(k,)]))));max_reference_error=max(max_reference_error,error);assert error<2e-16
    decimal_checks+=1
   metrics[name]=dict(original_RMS_error=original_rms,candidate_RMS_error=candidate_rms,improvement=original_rms/max(candidate_rms,1e-300))
  rows.append(dict(label=row['label'],kind=row['kind'],metrics=metrics))
result=dict(status='passed',producer=ref(__file__),parent=ref(p),guard=ref(ROOT/'tracer-increment-preflight-v2-cpu-guard.json'),initial_attempt=spec['initial_attempt'],independent_decimal_digits=70,independent_dense_columns=decimal_checks,maximum_saved_reference_error_against_Decimal=max_reference_error,maximum_reference_conservative_face_flux_residual=max_ref_residual,cases=rows,precision_admission=True,production_sources_changed=False,new_ocean_steps=0,decision='Actual native isolated kernels pass constant/dry/forced controls and the declared>=2x near-constant precision gain. Independent dense Decimal and conservative face-flux equations validate the logical reference. Admit a separately versioned complete annual comparison with fresh baseline/product and unchanged criteria. No production adoption or original-case promotion follows.')
(ROOT/'tracer-increment-preflight-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))
