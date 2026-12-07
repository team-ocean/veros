"""Inspect a saved refined eigenmode without rebuilding training trajectories."""

from pathlib import Path
import hashlib
import json
import sys
import time

root = Path(__file__).parent
directory = root / "fine-reduced-arnoldi"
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

from fine_reduced_coordinates import build
parent_layout = root / "fine-mode-layout/products.json"
layout = json.loads(parent_layout.read_text())
layout_path = Path(layout["layout_snapshot"]["path"])
assert reference(layout_path)["sha256"] == layout["layout_snapshot"]["sha256"]
with np.load(layout_path) as data:
    arrays = {name: data[name] for name in data.files}
core, embed, lift, kinematic_error = build(layout, arrays)
report.update(layout_parent=reference(parent_layout), reduction_source=reference(root/"fine_reduced_coordinates.py"),
              full_dimension=state.size, reduced_dimension=core.size,
              candidate_kinematic_error=float(np.linalg.norm(kinematic_error(vector))))

def native(v):
    real = np.asarray(adapter.product(state,inputs,v.real,zero))
    if np.iscomplexobj(v):
        result = real + 1j*np.asarray(adapter.product(state,inputs,v.imag,zero))
        report["new_ocean_operator_calls"] += 2
    else:
        result = real
        report["new_ocean_operator_calls"] += 1
    return result


from scipy.sparse.linalg import LinearOperator, eigs, ArpackNoConvergence
rng=np.random.default_rng(915)
report["inactive_nilpotence"] = []
wrow = next(row for row in layout["fields"] if row["name"]=="w")
for trial in range(2):
    inactive = rng.normal(size=state.size)
    inactive[core]=0
    inactive[wrow["offset"]:wrow["offset"]+wrow["size"]:3]=0
    initial_norm=np.linalg.norm(inactive)
    for power in range(3):
        inactive=native(inactive)
        assert np.max(abs(inactive[core]))<1e-11
    ratio=float(np.linalg.norm(inactive)/initial_norm)
    report["inactive_nilpotence"].append(dict(trial=trial,three_step_norm_ratio=ratio))
    save()
    assert ratio<1e-12,ratio

calls=[0]
class OperatorBudget(Exception):
    pass

def reduced_action(v):
    calls[0]+=1
    if calls[0]>1800:
        raise OperatorBudget()
    result=native(embed(v))[core]
    if calls[0]%128==0:
        report["reduced_operator_calls"]=calls[0]
        save()
    return result

operator=LinearOperator((core.size,core.size),matvec=reduced_action,dtype=np.float64)
start_vector=vector[core].real
begin=time.perf_counter()
try:
    values,vectors=eigs(operator,k=4,which="LM",v0=start_vector,ncv=80,tol=1e-10,maxiter=20)
    report["arnoldi_stopping"]="converged"
except ArpackNoConvergence as error:
    values,vectors=error.eigenvalues,error.eigenvectors
    report["arnoldi_stopping"]="iteration_limit"
except OperatorBudget:
    values,vectors=np.empty(0,complex),np.empty((core.size,0),complex)
    report["arnoldi_stopping"]="operator_budget"
report.update(reduced_operator_calls=calls[0],arnoldi_seconds=time.perf_counter()-begin,eigenpairs=[])
save()
full_vectors=[]
full_images=[]
for index,eigenvalue in enumerate(values):
    full=lift(vectors[:,index],eigenvalue,native)
    full/=np.linalg.norm(full)
    image=native(full)
    residual=float(np.linalg.norm(image-eigenvalue*full))
    resolved=bool(residual<min(1e-5,abs(1-abs(eigenvalue))))
    report["eigenpairs"].append(dict(real=float(eigenvalue.real),imag=float(eigenvalue.imag),modulus=float(abs(eigenvalue)),
                                    original_full_state_residual=residual,resolved=resolved))
    full_vectors.append(full)
    full_images.append(image)
    save()
target=directory/"eigenvectors.npz"
np.savez_compressed(target,state=state,inputs=inputs,core=core,values=values,reduced_vectors=vectors,
                    full_vectors=np.asarray(full_vectors),full_images=np.asarray(full_images))
report.update(status="measured",snapshot=reference(target),
              original_stability_gate_passed=bool(report["arnoldi_stopping"]=="converged" and len(values)==4 and all(row["resolved"] and row["modulus"]<1 for row in report["eigenpairs"])),
              scope="Largest-modulus Arnoldi in 20544 retained coordinates after native no-feedback and three-step nilpotence checks for discarded histories, with current w reconstructed by continuity. Requested four eigenpairs with ncv=80, tolerance 1e-10, maxiter=20 and 1800-product budget. Every returned vector is lifted and checked against the original 76032-coordinate Jacobian and unchanged residual/branch gates. No stability acceptance follows from unresolved or missing eigenpairs.")
save()
print(json.dumps(dict(seconds=report["seconds"],arnoldi_stopping=report["arnoldi_stopping"],calls=calls[0],eigenpairs=report["eigenpairs"],stable=report["original_stability_gate_passed"])))
