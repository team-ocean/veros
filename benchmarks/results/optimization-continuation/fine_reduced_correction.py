"""Inspect a saved refined eigenmode without rebuilding training trajectories."""

from pathlib import Path
import hashlib
import json
import sys
import time

root = Path(__file__).parent
directory = root / "fine-reduced-correction"
assert not (directory / "products.json").exists()
directory.mkdir(exist_ok=True)
frozen = root / "statistics-perturbation-resume"
manifest = json.loads((frozen / "physics-manifest.json").read_text())
physics = (frozen / "physics").resolve()
for name, digest in {**manifest["physics_source_sha256"], **manifest["native_extensions"]}.items():
    assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest
sys.path.insert(0, str(physics))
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
assert {name: digest for name, digest in prior["provenance"]["source_sha256"].items()
        if name.startswith("veros/")} == manifest["physics_source_sha256"]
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

from fine_reduced_coordinates import build as reduced_coordinates
from fine_kinematic_preconditioner import build as approximate_model
from scipy.sparse.linalg import LinearOperator, lgmres
layout_parent=root/"fine-mode-layout/products.json"
layout=json.loads(layout_parent.read_text())
layout_path=Path(layout["layout_snapshot"]["path"])
assert reference(layout_path)["sha256"]==layout["layout_snapshot"]["sha256"]
with np.load(layout_path) as data:
    arrays={name:data[name] for name in data.files}
core,embed,lift,kinematic_error=reduced_coordinates(layout,arrays)
full_vector,full_image=vector.copy(),image.copy()

def native(v):
    report["new_ocean_operator_calls"]+=2
    return (np.asarray(adapter.product(state,inputs,v.real,zero))
            +1j*np.asarray(adapter.product(state,inputs,v.imag,zero)))

def reduced_native(v):
    return native(embed(v))[core]

vector=full_vector[core]/np.linalg.norm(full_vector[core])
image=reduced_native(vector)
value=np.vdot(vector,image)
residual=image-value*vector
base_inverse,base_model,metrics=approximate_model(layout,arrays,value)
metrics.pop("kinematic_error")
report.update(layout_parent=reference(layout_parent),reduction_source=reference(root/"fine_reduced_coordinates.py"),
              preconditioner_source=reference(root/"fine_kinematic_preconditioner.py"),preconditioner_metrics=metrics,
              reduced_dimension=core.size,reduced_candidate=dict(real=float(value.real),imag=float(value.imag),residual=float(np.linalg.norm(residual))))

def project(v):
    return v-vector*np.vdot(vector,v)
tracer_names = {"temp", "salt", "dtemp", "dsalt", "dHd"}
tracer_mask = np.zeros(state.size, dtype=bool)
field_layout = {row["name"]:row for row in layout["fields"]}
for name in tracer_names:
    row = field_layout[name]
    tracer_mask[row["offset"]:row["offset"]+row["size"]] = True

def tracer_action(x, inverse):
    parts = {name: x[row["offset"]:row["offset"]+row["size"]].reshape(-1,3)
             for name,row in field_layout.items() if name in tracer_names}
    result = np.zeros_like(x)
    for name, derivative in (("temp","dtemp"),("salt","dsalt")):
        a = 1 - settings["dt_tracer"]/(10*86400)
        beta = .5 + settings["AB_eps"]
        matrix = np.zeros((6,6))
        matrix[0,0],matrix[0,4],matrix[1,0],matrix[2,1] = a,-beta,1,1
        matrix[3,5],matrix[5,4] = 1,1
        action = np.linalg.inv(value*np.eye(6)-matrix) if inverse else matrix
        pair = np.concatenate((parts[name],parts[derivative]),axis=1) @ action.T
        for label, data in ((name,pair[:,:3]),(derivative,pair[:,3:])):
            row = field_layout[label]
            result[row["offset"]:row["offset"]+row["size"]] = data.reshape(-1)
    matrix = np.array([[0,0,1],[0,0,0],[0,1,0]])
    action = np.linalg.inv(value*np.eye(3)-matrix) if inverse else matrix
    row = field_layout["dHd"]
    result[row["offset"]:row["offset"]+row["size"]] = (parts["dHd"] @ action.T).reshape(-1)
    return result

settings = layout["settings"]
def triangular_inverse(rhs):
    qrhs = rhs.copy()
    qrhs[tracer_mask] = 0
    q = base_inverse(qrhs)
    q[tracer_mask] = 0
    forced = np.zeros_like(rhs)
    forced[tracer_mask] = rhs[tracer_mask] + native(q)[tracer_mask]
    return q + tracer_action(forced, True)

def triangular_model(x):
    q = x.copy()
    q[tracer_mask] = 0
    result = base_model(q)
    result[tracer_mask] = native(q)[tracer_mask]
    return result + tracer_action(x, False)


def reduced_inverse(rhs):
    return triangular_inverse(embed(rhs))[core]

def reduced_model(v):
    return triangular_model(embed(v))[core]

inverse_vector=reduced_inverse(vector)
denominator=np.vdot(vector,inverse_vector)
assert abs(denominator)>1e-12*np.linalg.norm(inverse_vector)
def preconditioner(rhs):
    result=reduced_inverse(project(rhs))
    result-=inverse_vector*(np.vdot(vector,result)/denominator)
    return project(result)+vector*np.vdot(vector,rhs)

rhs=project(residual)
trial=project(preconditioner(rhs))
algebra_error=float(np.linalg.norm(project(value*trial-reduced_model(trial))-rhs)/np.linalg.norm(rhs))
report["projected_model_algebra_residual"]=algebra_error
save()
assert algebra_error<1e-8,algebra_error
calls=[0]
def apply(v):
    calls[0]+=1
    p=project(v)
    return project(value*p-reduced_native(p))+vector*np.vdot(vector,v)

iterations=[]
begin=time.perf_counter()
def callback(coordinates):
    error=float(np.max(abs(apply(preconditioner(coordinates))-rhs))/np.max(abs(rhs))) if np.linalg.norm(coordinates) else 1.
    iterations.append(dict(iteration=len(iterations)+1,operator_calls=calls[0],original_residual=error,seconds=time.perf_counter()-begin))
operator=LinearOperator((core.size,core.size),matvec=lambda v:apply(preconditioner(v)),dtype=complex)
coordinates,info=lgmres(operator,rhs,rtol=1e-9,atol=0,inner_m=30,outer_k=10,maxiter=4,callback=callback)
correction=project(preconditioner(coordinates))
defect=project(value*correction-reduced_native(correction))-rhs
error=float(np.max(abs(defect))/np.max(abs(rhs)))
report["correction"]=dict(inner_info=int(info),original_projected_equation_residual=error,iterations=iterations,
                          operator_calls=calls[0],seconds=time.perf_counter()-begin)
if info==0 and error<1e-5:
    candidate=(vector+correction)/np.linalg.norm(vector+correction)
    reduced_image=reduced_native(candidate)
    eigenvalue=np.vdot(candidate,reduced_image)
    full_vector=lift(candidate,eigenvalue,native)
    full_vector/=np.linalg.norm(full_vector)
    full_image=native(full_vector)
    residual=float(np.linalg.norm(full_image-eigenvalue*full_vector))
    report["corrected_candidate"]=dict(real=float(eigenvalue.real),imag=float(eigenvalue.imag),modulus=float(abs(eigenvalue)),
                                        original_full_state_residual=residual,resolved=bool(residual<min(1e-5,abs(1-abs(eigenvalue)))))
target=directory/"correction.npz"
np.savez_compressed(target,state=state,inputs=inputs,core=core,vector=full_vector,mapped_vector=full_image,
                    reduced_vector=vector,correction=correction,defect=defect,rhs=rhs)
report.update(status="measured",snapshot=reference(target),
              scope="Right-preconditioned projected Jacobi-Davidson correction in the retained physical coordinates. The approximate block-triangular inverse uses native velocity-to-tracer coupling and a constrained inverse. Four outer iterations are retained. A successful correction must also lift to a vector satisfying the original full-state eigenpair residual gate; one mode does not certify dominant-spectrum coverage.")
save()
print(json.dumps(dict(seconds=report["seconds"],algebra=algebra_error,correction=report["correction"],candidate=report.get("corrected_candidate"))))
