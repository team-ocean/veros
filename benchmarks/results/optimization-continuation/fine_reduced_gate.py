"""Inspect a saved refined eigenmode without rebuilding training trajectories."""

from pathlib import Path
import hashlib
import json
import sys
import time

root = Path(__file__).parent
directory = root / "fine-reduced-gate"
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

rng=np.random.default_rng(814)
report["discarded_coordinate_checks"] = []
for trial in range(2):
    inactive = rng.normal(size=state.size)
    inactive[core] = 0
    w = next(row for row in layout["fields"] if row["name"]=="w")
    inactive[w["offset"]:w["offset"]+w["size"]:3] = 0
    action = native(inactive)
    error = float(np.max(abs(action[core])))
    report["discarded_coordinate_checks"].append(dict(trial=trial, retained_output_maximum=error))
    save()
    assert error<1e-11,error
reduced = rng.normal(size=core.size)
np.testing.assert_array_equal(embed(reduced)[core],reduced)
embedded=embed(reduced)
action=native(embedded)
error=float(np.linalg.norm(kinematic_error(action))/np.linalg.norm(action))
report["image_kinematic_error"]=error
assert error<1e-12,error
lifted=lift(vector[core],value,native)
new_image=native(lifted)
report["lifted_saved_candidate"] = dict(original_residual=float(np.linalg.norm(new_image-value*lifted)/np.linalg.norm(lifted)),
                                         relative_vector_change=float(np.linalg.norm(lifted-vector)/np.linalg.norm(vector)))
target=directory/"products.npz"
np.savez_compressed(target,core=core,embedded_random=embedded,native_image=action,lifted_candidate=lifted,lifted_image=new_image,
                    state=state,inputs=inputs)
report.update(status="passed",snapshot=reference(target),scope="Native structural gate for a reduced fixed-mixing basin map. Retain current T/S/u/v, previous AB tendencies, and two pressure slots; reconstruct current w from continuity. Inactive histories have no retained feedback in two independent products, and native images satisfy the kinematic relation. A reduced eigenpair still requires independently verified full-state lifting and dominant-spectrum coverage.")
save()
print(json.dumps(dict(seconds=report["seconds"],reduced_dimension=core.size, discarded=report["discarded_coordinate_checks"],kinematic=error,lift=report["lifted_saved_candidate"])))
