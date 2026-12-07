"""Extract from stored original-map products without another ocean evaluation."""
from pathlib import Path
import hashlib,json,time
import numpy as np
from scipy.linalg import eig,eigh
root=Path(__file__).parent
output=root/'fine-saved-subspace.json';assert not output.exists()
started=time.perf_counter();parents=[];arrays=[];sources=[]
for directory,key in [('fine-harmonic-ritz','basis_products'),('fine-inverse-refinement',None)]:
 path=root/directory/'products.json';report=json.loads(path.read_text());sources.append(report['provenance']['source_sha256'])
 reference=report[key] if key else report['iterations'][-1]['snapshot']
 snapshot=Path(reference['path']);assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==reference['sha256']
 parents.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),snapshot=reference))
 with np.load(snapshot) as data:arrays.append({k:data[k] for k in data.files})
assert sources[0]==sources[1]
assert all(np.array_equal(arrays[0][k],arrays[1][k]) for k in ('state','inputs'))
x=np.column_stack((arrays[0]['basis'],arrays[1]['vectors']))
y=np.column_stack((arrays[0]['mapped_basis'],arrays[1]['mapped_vectors']))
q,s,vt=np.linalg.svd(x,full_matrices=False);keep=s>s[0]*1e-10;q=q[:,keep];aq=(y@vt.T[:,keep])/s[keep]
h=q.T@aq;bq=q-aq
ordinary,ov=np.linalg.eig(h);harmonic,hv=eig(bq.T@bq,bq.T@q);harmonic=1-harmonic
rows=[]
def audit(value,coefficients,label):
 v=q@coefficients;av=aq@coefficients;residual=float(np.linalg.norm(av-value*v)/np.linalg.norm(v));margin=max(0,1-abs(value))
 rows.append(dict(method=label,value_real=float(value.real),value_imag=float(value.imag),modulus=float(abs(value)),original_product_residual=residual,resolved_candidate=bool(residual<min(1e-5,margin))))
for label,values,vectors in [('ordinary',ordinary,ov),('harmonic',harmonic,hv)]:
 for i in np.argsort(abs(values))[::-1][:6]:
  if np.isfinite(values[i]):audit(values[i],vectors[:,i],label)
# Refine the vector for each candidate by minimizing its original-map residual.
gram=aq.T@aq
for start in np.concatenate((ordinary,harmonic)):
 if not np.isfinite(start) or abs(start)<.95 or abs(start)>1.05:continue
 value=start
 for _ in range(4):
  loss=gram-value*h.T-value.conjugate()*h+abs(value)**2*np.eye(q.shape[1])
  _,vectors=eigh(loss,subset_by_index=(0,0));c=vectors[:,0]
  value=np.vdot(c,h@c)/np.vdot(c,c)
 audit(value,c,'refined_rayleigh')
record=dict(status='measured',seconds=time.perf_counter()-started,parent_reports=parents,retained_source_sha256=sources[0],basis_dimension=q.shape[1],singular_values=s.tolist(),new_ocean_operator_calls=0,new_inverse_solves=0,candidates=rows,scope='Original-map residuals extracted from preserved basis products of identical recorded sources, state, and inputs. Resolved candidates are not dominant-spectrum coverage or a full stability certificate.')
output.write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({k:record[k] for k in ('status','seconds','basis_dimension','new_ocean_operator_calls')}))
for label in ('ordinary','harmonic','refined_rayleigh'):
 candidates=[r for r in rows if r['method']==label];print(label,min(candidates,key=lambda r:r['original_product_residual']))
