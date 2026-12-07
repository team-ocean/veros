"""Test a saved inverse-image correction space before new shifted solves."""

from pathlib import Path
import hashlib,json,time
import numpy as np
from scipy.linalg import eigh,lstsq
root=Path(__file__).parent
output=root/'fine-shifted-coarse-projection.json'
assert not output.exists()
started=time.perf_counter()
parents=[]
records=[]
for name in ('fine-inverse-image-extraction.json','fine-shifted-refinement/products.json','fine-inverse-arnoldi/products.json'):
    path=root/name
    records.append(json.loads(path.read_text()))
    parents.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
extraction,shifted,arnoldi=records
reference=extraction['parent_snapshot']
path=Path(reference['path'])
assert hashlib.sha256(path.read_bytes()).hexdigest()==reference['sha256']
with np.load(path) as data:q,h=data['basis'],data['hessenberg']
m=q.shape[1]-1
y=q@h[:m+1,:m]
ay=y-q[:,:m]
u,s,vt=np.linalg.svd(y,full_matrices=False)
keep=s>s[0]*1e-10
u=u[:,keep]
au=ay@vt.T[:,keep]/s[keep]
projected=u.T@au
gram=au.T@au
best=min(extraction['candidates'],key=lambda row:row['inferred_original_residual'])
value=complex(best['value_real'],best['value_imag'])
for _ in range(8):
    loss=gram-value*projected.T-value.conjugate()*projected+abs(value)**2*np.eye(u.shape[1])
    _,rotation=eigh(loss,subset_by_index=(0,0))
    coefficients=rotation[:,0]
    value=np.vdot(coefficients,projected@coefficients)/np.vdot(coefficients,coefficients)
rhs=u@coefficients
sigma=complex(shifted['initial_candidate']['value_real'],shifted['initial_candidate']['value_imag'])
matrix=sigma*y-ay
correction,_,rank,singular=lstsq(matrix,rhs,cond=1e-12)
residual=matrix@correction-rhs
column_errors=np.array([row['inner_original_residual']*max(abs(q[:,i])) for i,row in enumerate(arnoldi['inverse_steps'][:m])])
error_bound=float(abs(correction)@column_errors/max(abs(rhs)))
report=dict(status='measured',seconds=time.perf_counter()-started,
            producer=dict(path=__file__,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
            parents=parents,parent_snapshot=reference,correction_space_rank=int(rank),
            relative_l2_residual=float(np.linalg.norm(residual)/np.linalg.norm(rhs)),
            relative_inf_residual=float(max(abs(residual))/max(abs(rhs))),
            inferred_equation_error_bound_inf=error_bound,
            new_ocean_operator_calls=0,new_inverse_solves=0,
            scope='Best shifted-equation correction within the recorded inverse-image span, using A Y = Y-Q and measured original-equation errors. A projected result is a preconditioner diagnostic, not a new accepted original-map solve.')
output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('parents','producer','parent_snapshot')}))
