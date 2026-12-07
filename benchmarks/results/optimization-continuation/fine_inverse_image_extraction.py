"""Extract original-map candidates from verified inverse Arnoldi equations."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np
from scipy.linalg import eig, eigh

root = Path(__file__).parent
parent = root / 'fine-inverse-arnoldi/products.json'
prior = json.loads(parent.read_text())
assert prior['status'] == 'measured'
path = root / 'fine-inverse-image-extraction.json'
assert not path.exists()
started = time.perf_counter()
reference = prior['extractions'][-1]['snapshot']
snapshot = Path(reference['path'])
assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == reference['sha256']
steps = prior['extractions'][-1]['iteration']
assert all(row['inner_info']==0 and row['inner_original_residual']<1e-5 for row in prior['inverse_steps'][:steps])
with np.load(snapshot) as data:
    q = data['basis']
    h = data['hessenberg'][:steps+1, :steps]
    state, inputs = data['state'], data['inputs']
# Y=(I-A)^-1 Q. Every column has an independently measured original-equation error.
y = q[:, :steps+1] @ h
ay = y - q[:, :steps]
errors = np.array([np.sqrt(state.size)*row['inner_original_residual']*max(abs(q[:,i]))
                   for i,row in enumerate(prior['inverse_steps'][:steps])])
u, singular, vt = np.linalg.svd(y, full_matrices=False)
keep = singular > singular[0]*1e-10
u = u[:, keep]
transform = vt.T[:, keep]/singular[keep]
au = ay @ transform
projected = u.T @ au
basis_minus = u-au
ordinary, ov = np.linalg.eig(projected)
harmonic, hv = eig(basis_minus.T@basis_minus, basis_minus.T@u)
harmonic = 1-harmonic
rows = []

def audit(value, coefficients, method):
    vector, mapped = u@coefficients, au@coefficients
    norm = np.linalg.norm(vector)
    residual = np.linalg.norm(mapped-value*vector)/norm
    bound = errors @ abs(transform@coefficients)/norm
    rows.append(dict(method=method, value_real=float(value.real), value_imag=float(value.imag),
                     modulus=float(abs(value)), inferred_original_residual=float(residual),
                     inverse_equation_error_bound=float(bound),
                     candidate_below_gate=bool(residual+bound<min(1e-5, max(0, 1-abs(value))))))

for label, values, vectors in [('ordinary', ordinary, ov), ('harmonic', harmonic, hv)]:
    for index in np.argsort(abs(values))[::-1][:6]:
        if np.isfinite(values[index]):
            audit(values[index], vectors[:,index], label)
gram = au.T@au
for start in np.concatenate((ordinary,harmonic)):
    if not np.isfinite(start) or not .9 < abs(start) < 1.1:
        continue
    value = start
    for _ in range(8):
        loss = gram-value*projected.T-value.conjugate()*projected+abs(value)**2*np.eye(u.shape[1])
        _, rotation = eigh(loss, subset_by_index=(0,0))
        coefficients = rotation[:,0]
        value = np.vdot(coefficients,projected@coefficients)/np.vdot(coefficients,coefficients)
    audit(value, coefficients, 'refined_rayleigh')
record = dict(status='measured', seconds=time.perf_counter()-started,
              producer=dict(path=__file__, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
              parent_snapshot=reference, basis_rank=u.shape[1], inverse_image_singular_values=singular.tolist(),
              new_ocean_operator_calls=0, new_inverse_solves=0, candidates=rows,
              scope='A Y = Y-Q up to recorded original inverse-equation errors. Residual proxies include a conservative column-error bound. Candidates still require independent original-map checks and dominant-spectrum coverage before stability acceptance.')
path.write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(seconds=record['seconds'],rank=u.shape[1],best=min(rows,key=lambda r:r['inferred_original_residual']))))
