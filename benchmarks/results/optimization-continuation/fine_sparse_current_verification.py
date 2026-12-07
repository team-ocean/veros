"""Inspect a saved refined eigenmode without rebuilding training trajectories."""

from pathlib import Path
import hashlib
import json
import sys
import time

root = Path(__file__).parent
directory = root / "fine-sparse-current-verification"
assert not (directory / "products.json").exists()
directory.mkdir(exist_ok=True)
frozen = root / "statistics-perturbation-resume"
manifest = json.loads((frozen / "physics-manifest.json").read_text())
physics = (frozen / "physics").resolve()
for name, digest in {**manifest["physics_source_sha256"], **manifest["native_extensions"]}.items():
    assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from veros.ocean_response import OceanMap


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


parent = root / "fine-projected-correction/products.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "measured"

snapshot = Path(prior["iterations"][0]["snapshot"]["path"])
assert reference(snapshot)["sha256"] == prior["iterations"][0]["snapshot"]["sha256"]
with np.load(snapshot) as data:
    state, inputs = data["state"], data["inputs"]
    vector, old_image = data["vector"], data["mapped_vector"]
started = time.perf_counter()
report = dict(
    status="running", producer=reference(Path(__file__)), parent=reference(parent), snapshot=reference(snapshot),
    frozen_manifest=reference(frozen / "physics-manifest.json"),
    current_model_sources=[reference(Path(name)) for name in (
        "benchmarks/ad_demos/research_ocean.py", "benchmarks/ad_demos/adjusted_basin.py")],
    new_reference_training_steps=0, new_inverse_solves=0, new_ocean_operator_calls=0,
)
output = directory / "products.json"


def save():
    report["seconds"] = time.perf_counter() - started
    output.write_text(json.dumps(report, indent=2) + "\n")


from benchmarks.ad_demos.provenance import collect
report["provenance"] = collect(prior["config"], source_directory=directory/"sources")
report["runtime_source_scope"] = "Current workspace Veros package; frozen manifest identifies parent evidence only."
save()
# The Cartesian basin has uniform aligned cells. Saved dynamic inputs restore
# every floating field; this setup supplies only matching shapes and discrete masks.
ocean = ResearchOcean(prior["config"], CASES["closure_equilibrium"])
settings = dict(ocean.sim.state.settings.items())
settings.update(nx=16, ny=20, nz=8, dt_tracer=10800.0, dt_mom=150.0)
fine = type(ocean.sim)(override=settings)
fine.setup()
prepared = fine.prepare_integrator(record_diagnostics=(), checkpoint=True)
adapter = OceanMap(prepared, {}, lambda c: jnp.zeros(1))
assert state.size == adapter.state.size == 76032
carry, parameters = adapter.inputs.unpack(inputs)
np.testing.assert_array_equal(adapter.inputs.pack((carry, parameters)), inputs)
mapped = np.asarray(adapter.mapping(state, inputs))
report["new_ocean_operator_calls"] += 1
report["root_residual"] = float(np.max(abs(state - mapped)))
assert report["root_residual"] < 1e-11
save()
zero = jnp.zeros_like(inputs)
image = (np.asarray(adapter.product(state, inputs, vector.real, zero))
         + 1j * np.asarray(adapter.product(state, inputs, vector.imag, zero)))
report["new_ocean_operator_calls"] += 2
report["saved_image_relative_difference"] = float(np.linalg.norm(image - old_image) / np.linalg.norm(old_image))
np.testing.assert_allclose(image, old_image, rtol=1e-9, atol=1e-11)
value = np.vdot(vector, image) / np.vdot(vector, vector)
residual = image - value * vector
report["candidate"] = dict(real=float(value.real), imag=float(value.imag), modulus=float(abs(value)),
                           original_residual=float(np.linalg.norm(residual) / np.linalg.norm(vector)))

from fine_sparse_coordinates import build
from scipy import sparse,linalg
from scipy.sparse.linalg import splu
matrix_parent=root/"fine-sparse-jacobian/products.json"
matrix_record=json.loads(matrix_parent.read_text())
inverse_parent=root/"fine-sparse-inverse/products.json"
inverse_record=json.loads(inverse_parent.read_text())
assert matrix_record["status"]=="passed" and inverse_record["arnoldi_stopping"]=="converged"
layout_parent=root/"fine-mode-layout/products.json"
layout=json.loads(layout_parent.read_text())
def checked(record):
    path=Path(record["path"])
    assert reference(path)["sha256"]==record["sha256"]
    return path
with np.load(checked(layout["layout_snapshot"])) as data:
    arrays={name:data[name] for name in data.files}
core,embed,lift,kinematic_error,embedding=build(layout,arrays)
with np.load(checked(inverse_record["snapshot"])) as data:
    values,vectors=data["values"],data["vectors"]
    np.testing.assert_array_equal(data["core"],core)
report.update(matrix_parent=reference(matrix_parent),inverse_parent=reference(inverse_parent),
              coordinate_source=reference(root/"fine_sparse_coordinates.py"),eigenpairs=[],new_shifted_solve_attempts=0)
def native(v):
    real=np.asarray(adapter.product(state,inputs,v.real,zero))
    if np.iscomplexobj(v):
        report["new_ocean_operator_calls"]+=2
        return real+1j*np.asarray(adapter.product(state,inputs,v.imag,zero))
    report["new_ocean_operator_calls"]+=1
    return real
full_vectors,full_images=[],[]
for index,value in enumerate(values):
    full=lift(vectors[:,index],value,native)
    full/=np.linalg.norm(full)
    image=native(full)
    residual=float(np.linalg.norm(image-value*full))
    row=dict(real=float(value.real),imag=float(value.imag),modulus=float(abs(value)),
             original_full_state_residual=residual,resolved=bool(residual<min(1e-5,abs(1-abs(value)))))
    report["eigenpairs"].append(row)
    full_vectors.append(full);full_images.append(image)
    save()
    assert row["resolved"],row
# Verify a full arbitrary-RHS inverse using the discarded-history polynomial.
local=sparse.load_npz(checked(matrix_record["local_matrix"]))
insertion=sparse.load_npz(checked(matrix_record["pressure_insertion"]))
with np.load(checked(matrix_record["pressure_rows"])) as data: pressure=data["rows"]
with np.load(checked(inverse_record["woodbury_snapshot"])) as data:
    images,schur_factor,pivots=data["images"],data["schur_factor"],data["pivots"]
factor=splu((sparse.eye(core.size)-local).tocsc())
def represented(v):
    return local@v+insertion@(pressure@v)
def direct(rhs):
    base=factor.solve(rhs)
    return base+images@linalg.lu_solve((schur_factor,pivots),pressure@base)
def solve(rhs):
    solution=direct(rhs)
    for refinement in range(3):
        defect=rhs-(solution-represented(solution))
        if np.max(abs(defect))/np.max(abs(rhs))<1e-10:break
        solution+=direct(defect)
    return solution
field_layout={row["name"]:row for row in layout["fields"]}
def part(v,name):
    row=field_layout[name]
    return v[row["offset"]:row["offset"]+row["size"]].reshape(-1,3)
rng=np.random.default_rng(1215)
rhs=rng.normal(size=state.size)
first=native(rhs);second=native(first);third=native(second)
retained=solve(third[core])
y=embed(retained)
for name in ("temp","salt","u","v"):
    data=part(y,name);c=part(third,name)
    data[:,1]=c[:,1]+data[:,0];data[:,2]=c[:,2]+data[:,1]
for name in ("du","dv","dtemp","dsalt"):
    data=part(y,name);c=part(third,name)
    data[:,2]=c[:,2]+data[:,1];data[:,0]=c[:,0]+data[:,2]
data=part(y,"w");c=part(third,"w")
data[:,0]+=kinematic_error(third)
data[:,1]=c[:,1]+data[:,0];data[:,2]=c[:,2]+data[:,1]
data=part(y,"psi");c=part(third,"psi")
data[:,1]=c[:,1]+data[:,0]-np.mean(data[:,0])
data[:,2]=c[:,2]+data[:,1]-np.mean(data[:,1])
provisional=native(y)
data=part(y,"dHd");c=part(third,"dHd")
data[:,1]=c[:,1]+part(provisional,"dHd")[:,1]
data[:,2]=c[:,2]+data[:,1];data[:,0]=c[:,0]+data[:,2]
solution=rhs+first+second+y
error=float(np.max(abs(solution-native(solution)-rhs))/np.max(abs(rhs)))
report.update(full_inverse_original_equation_residual=error,new_shifted_solve_attempts=1)
save()
assert error<1e-5,error
target=directory/"verified.npz"
np.savez_compressed(target,state=state,inputs=inputs,values=values,full_vectors=np.asarray(full_vectors),full_images=np.asarray(full_images),
                    inverse_rhs=rhs,inverse_solution=solution)
report.update(status="passed",snapshot=reference(target),
              scope="Eight shift-invert modes lifted and independently checked against the original current-workspace 76032-coordinate Jacobian. A full arbitrary-RHS (I-A) inverse is also checked using the three-step history decomposition and the exact retained-coordinate inverse. The eight nearest-shift modes do not establish largest-modulus coverage or complete reference stability.")
save()
print(json.dumps(dict(seconds=report["seconds"],eigenpairs=report["eigenpairs"],full_inverse_error=error)))
