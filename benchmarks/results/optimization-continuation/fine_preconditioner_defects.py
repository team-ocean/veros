"""Inspect a saved refined eigenmode without rebuilding training trajectories."""

from pathlib import Path
import hashlib
import json
import sys
import time

root = Path(__file__).parent
directory = root / "fine-preconditioner-defects"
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

import fine_companion_preconditioner as local
import fine_pressure_preconditioner as pressure
parent_layout = root / "fine-mode-layout/products.json"
layout = json.loads(parent_layout.read_text())
layout_path = Path(layout["layout_snapshot"]["path"])
assert reference(layout_path)["sha256"] == layout["layout_snapshot"]["sha256"]
with np.load(layout_path) as data:
    arrays = {name: data[name] for name in data.files}
np.testing.assert_array_equal(arrays["state"], state)
np.testing.assert_array_equal(arrays["inputs"], inputs)
def project(v):
    return v - vector * np.vdot(vector, v)
rhs = project(residual)
report["layout_parent"] = reference(parent_layout)
report["models"] = []
stored = dict(state=state, inputs=inputs, vector=vector, residual=rhs)
for name, module in (("local", local), ("pressure", pressure)):
    inverse, model, metrics = module.build(layout, arrays, value)
    direction = project(inverse(rhs))
    native_image = (np.asarray(adapter.product(state, inputs, direction.real, zero))
                    + 1j*np.asarray(adapter.product(state, inputs, direction.imag, zero)))
    report["new_ocean_operator_calls"] += 2
    approximate_image = model(direction)
    row = dict(name=name, source=reference(Path(module.__file__)), fields=[])
    for field in layout["fields"]:
        region = slice(field["offset"], field["offset"]+field["size"])
        difference = native_image[region] - approximate_image[region]
        slots = arrays["indices_"+field["name"]] % 3
        updated = 1 if field["name"] in ("du","dv","dtemp","dsalt","dHd") else 0
        row["fields"].append(dict(name=field["name"], direction_norm=float(np.linalg.norm(direction[region])),
            rhs_norm=float(np.linalg.norm(rhs[region])),
            native_model_difference_norm=float(np.linalg.norm(difference)),
            inactive_history_difference_norm=float(np.linalg.norm(difference[slots != updated]))))
    report["models"].append(row)
    stored[name+"_direction"] = direction
    stored[name+"_native_image"] = native_image
    stored[name+"_model_image"] = approximate_image
    save()
target = directory / "directions.npz"
np.savez_compressed(target, **stored)
report.update(status="measured", snapshot=reference(target), scope="Native versus approximate-map actions on two preconditioned correction directions. The diagnostic isolates omitted field couplings; it is not a corrected eigenpair or stability acceptance.")
save()
print(json.dumps(dict(seconds=report["seconds"], models=report["models"])))
