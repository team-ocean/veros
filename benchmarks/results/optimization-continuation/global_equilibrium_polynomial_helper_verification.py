"""Check the queued correction against independent dense linear solutions."""
from pathlib import Path
import ast
import hashlib
import json
import time

import numpy as np
root=Path(__file__).resolve().parent
source=root/'global_equilibrium_polynomial_correction_gpu.py'
output=root/'global-equilibrium-polynomial-correction-helper-verification.json'
assert not output.exists()
function=next(node for node in ast.parse(source.read_text()).body if isinstance(node,ast.FunctionDef) and node.name=='correction')
namespace=dict(np=np)
exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
started=time.perf_counter()
mask=np.array([True,False,True,False])
a=np.zeros((4,4));a[np.ix_(mask,mask)]=[[0.8,1.4],[-0.1,0.3]]
rows=[]
for scale in (1.,1e-100):
    rhs=scale*np.array([2.,0.,-0.5,0.])
    previous=scale*np.array([0.25,0.,-0.3,0.])
    exact=np.linalg.solve(np.eye(4)-a,rhs)
    for degree in (1,4):
        calls=[]
        def apply(vector):
            calls.append(1)
            return a@vector
        candidate,diagnostic=namespace['correction'](apply,rhs,previous,mask,degree)
        error=float(np.max(abs(candidate-exact))/np.max(abs(exact)))
        assert error<1e-12 and not np.any(candidate[~mask])
        assert diagnostic['newton_admission'] and diagnostic['sensitivity_gate']
        assert diagnostic['native_residual']<1e-12
        rows.append(dict(rhs_scale=scale,degree=degree,relative_solution_error=error,native_products=len(calls),diagnostic=diagnostic))
output.write_text(json.dumps(dict(status='passed',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),source=dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest()),samples=rows,new_ocean_steps=0,seconds=time.perf_counter()-started,completed_case=False,scope='Four nonsymmetric dense-reference corrections with exact dry support and ordinary/tiny sensitivity units. Only the queued producer function is executed by AST extraction. This verifies the linear helper, not the global native product, actual correction, Newton admission or root.'),indent=2)+'\n')
