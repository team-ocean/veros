"""Bind saved global probes to the current default-compatibility SciPy-JAX map."""
from pathlib import Path
import ast
import copy
import hashlib
import json
import zipfile

root = Path(__file__).resolve().parent
output = root/'current-global-source-compatibility.json'
assert not output.exists()
parent_path = root/'geometry-equilibrium-gpu-current/result.json'
parent = json.loads(parent_path.read_text())
archive_path = Path(parent['provenance']['source_snapshot'])
checkpoint_path = root/'checkpoint-bulk-production-verification-focused/result.json'
checkpoint = json.loads(checkpoint_path.read_text())
assert checkpoint['status']=='passed' and checkpoint['only_two_transfer_assignments_changed'] and checkpoint['native_bitwise_parity_verified']

def digest(content):
    return hashlib.sha256(content).hexdigest()

def normalize(source, name, *, current):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)) and node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):
            node.body.pop(0)
        if name=='veros/integration.py' and isinstance(node,ast.ClassDef) and node.name=='PreparedIntegrator':
            moved = [item for item in node.body if isinstance(item,ast.FunctionDef) and item.name=='bathymetry_bounds']
            assert len(moved)==1
            node.body = [item for item in node.body if item not in moved]+moved
        if current and name=='benchmarks/ad_demos/m2.py' and isinstance(node,ast.Constant) and node.value=='No adjusted-response or closure cases match this selection':
            node.value='No M2 cases match this selection'
    if current and name=='veros/core/advection.py':
        imports = [item for item in tree.body if isinstance(item,ast.ImportFrom) and item.module=='veros']
        assert len(imports)==1 and sum(item.name=='runtime_settings' for item in imports[0].names)==1
        imports[0].names=[item for item in imports[0].names if item.name!='runtime_settings']
        function = next(item for item in tree.body if isinstance(item,ast.FunctionDef) and item.name=='calculate_velocity_on_wgrid_kernel')
        index = next(index for index,item in enumerate(function.body) if isinstance(item,ast.Assign) and ast.unparse(item)=='w_thickness = vs.dzw')
        branch = function.body[index+1]
        assert isinstance(branch,ast.If) and ast.unparse(branch.test)=='not runtime_settings.pyom_compatibility_mode'
        assert len(branch.body)==1 and not branch.orelse
        assert ast.unparse(branch.body[0])=='w_thickness = update(w_thickness, at[-1], 0.5 * w_thickness[-1])'
        replacement = ast.parse('w_thickness = update(vs.dzw, at[-1], 0.5 * vs.dzw[-1])').body[0]
        function.body[index:index+2]=[replacement]
    return ast.dump(tree,include_attributes=False)

rows=[]
with zipfile.ZipFile(archive_path) as archive:
    for name,old_digest in parent['provenance']['source_sha256'].items():
        if name.endswith('/triage.py'):
            continue
        old=archive.read(name)
        assert digest(old)==old_digest,name
        current=Path(name).read_bytes()
        row=dict(path=name,before_sha256=old_digest,after_sha256=digest(current))
        if digest(current)==old_digest:
            row['verification']='byte_identical'
        elif name=='veros/checkpointing.py':
            assert old_digest==checkpoint['before_source']['sha256'] and digest(current)==checkpoint['after_source']['sha256']
            row['verification']='two_assignment_batched_transfer_proof_and_native_bitwise_parity'
        elif name=='veros/core/external/solvers/petsc_jax.py':
            row['verification']='excluded_requires_explicit_scipy_jax_and_no_petsc_jax_import'
        else:
            assert normalize(old,name,current=False)==normalize(current,name,current=True),name
            row['verification']='same_executable_AST_with_documented_normalization'
        rows.append(row)
report=dict(status='passed',producer=dict(path=str(Path(__file__).resolve()),sha256=digest(Path(__file__).read_bytes())),parent=dict(path=str(parent_path),sha256=digest(parent_path.read_bytes())),archive=dict(path=str(archive_path),sha256=digest(archive_path.read_bytes())),checkpoint_proof=dict(path=str(checkpoint_path),sha256=digest(checkpoint_path.read_bytes())),sources=rows,runtime_requirements=dict(backend='jax',device='gpu',float_type='float64',linear_solver='scipy_jax',pyom_compatibility_mode=False,mpi_comm=None),normalizations=['Remove module/class/function docstrings and source formatting.','Compare the unchanged PreparedIntegrator.bathymetry_bounds method independently of its position in the class.','Normalize exactly one changed M2 CLI selection error string.','Fold exactly the added W-grid surface-thickness branch for required pyom_compatibility_mode=False; all remaining advection AST must match.'],new_ocean_steps=0,completed_case=False,scope='Source-compatibility proof for the saved global numerical probes only under the stated runtime requirements. Numerical kernels match on the native non-PyOM branch; PETSc is excluded and must remain unimported. Runtime probes must independently verify the saved state, native products and gates. No matrix case or other solver/compatibility mode is promoted.')
output.write_text(json.dumps(report,indent=2)+'\n')
print('Verified',len(rows),'source files for the constrained native configuration')
