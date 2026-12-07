"""Verify the annual sparse-LU hypothesis without additional model calls."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
root=Path(__file__).resolve().parent

def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
path=root/'annual-pressure-lu-gpu/result.json';r=json.loads(path.read_text());assert r['status']=='measured' and r['stage']=='complete'
checked(r['specification']);checked(r['producer']);source=r['pressure_override']
for name in ('original_source','experimental_source','helper'):checked(source[name])
pressure=[]
for row in r['pressure_solves']:
 if 'arrays' not in row:continue
 with np.load(checked(row['arrays'])) as a:
  solution=a['solution'].astype(np.longdouble);expected=np.zeros_like(solution);nx,ny=solution.shape
  for index,(di,dj) in enumerate(a['offsets']):
   for i in range(nx):
    for j in range(ny):
     if 0<=i+di<nx and 0<=j+dj<ny:expected[i,j]+=np.longdouble(a['diagonal_'+str(index)][i,j])*solution[i+di,j+dj]
  residual=expected-a['rhs'];scale=max(float(np.max(abs(a['rhs']))),np.finfo(float).tiny)
  relative=float(np.linalg.norm(np.asarray(residual/scale,dtype=float))/max(np.linalg.norm(a['rhs']/scale),1e-300))
  assert relative<1e-10
  np.testing.assert_allclose(residual,a['residual'],rtol=0,atol=1e-12*max(scale,1))
  pressure.append(dict(phase=row['phase'],independent_relative_residual=relative))
with np.load(checked(r['linearization'])) as a:
 baseline,tangent,chol=a['values'],a['tangent'],a['cholesky'];old_baseline=a['old_values'];np.testing.assert_allclose(tangent,a['old_tangent'],rtol=1e-5,atol=1e-9)
 def whiten(v):return solve_triangular(chol,np.asarray(v)[:,:60].reshape(-1),lower=True)
 baseline_change=float(np.linalg.norm(whiten(baseline-old_baseline)));target=whiten(tangent);results=[];previous=None
 for row in r['FD']:
  epsilon=row['epsilon'];plus_row=next(x for x in r['evaluations'] if x['label']==f'LU-plus-{epsilon}');minus_row=next(x for x in r['evaluations'] if x['label']==f'LU-minus-{epsilon}')
  with np.load(checked(plus_row['arrays'])) as p,np.load(checked(minus_row['arrays'])) as m:
   plus,minus=p['values'],m['values'];central=whiten((plus-minus)/(2*epsilon));errors=np.linalg.norm((central-target).reshape(12,15),axis=1);norms=np.linalg.norm(target.reshape(12,15),axis=1);passes=errors<=1e-8+2e-3*norms
   remainder=float(max(np.linalg.norm(whiten(plus-baseline)-epsilon*target),np.linalg.norm(whiten(minus-baseline)+epsilon*target)))
   order=None if previous is None or min(previous[1],remainder)<=1e-10 else float(np.log(previous[1]/remainder)/np.log(previous[0]/epsilon))
   np.testing.assert_allclose(errors,row['group_errors'],rtol=1e-12,atol=1e-14);assert np.array_equal(passes,row['groups_pass']);assert remainder==row['remainder_norm'];previous=(epsilon,remainder)
   results.append(dict(epsilon=epsilon,groups_passed=int(passes.sum()),remainder_norm=remainder,previous_scale_order=order))
assert not r['vertical_original_criterion_resolved'];assert results[-1]['previous_scale_order']<1.7 and max(x['remainder_norm'] for x in results)>1e-10
result=dict(status='passed',producer=ref(__file__),parent=ref(path),guard=ref(root/'annual-pressure-lu-gpu-guard.json'),representative_pressure_reconstructions=pressure,executed_pressure_solves=len(r['pressure_solves']),baseline_whitened_change_from_original=baseline_change,FD=results,decision='Independent sparse LU retains the ~1.3e-9 Taylor floor at unchanged criteria. Iterative pressure arithmetic alone does not explain it. Preserve failed annual admission; inspect other active physics or arithmetic before inference.',annual_admission_promoted=False,new_ocean_steps=0)
(root/'annual-pressure-lu-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
