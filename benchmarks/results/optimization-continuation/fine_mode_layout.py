"""Inspect a saved refined eigenmode without rebuilding training trajectories."""

from pathlib import Path
import hashlib
import json
import sys
import time

root = Path(__file__).parent
directory = root / "fine-mode-layout"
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
report["fields"] = []
arrays = dict(state=state, inputs=inputs, vector=vector, mapped_vector=image)
offset = 0
for name, indices, scale in adapter.state.fields:
    shape = getattr(carry.variables, name).shape
    coefficients = vector[offset:offset + indices.size]
    defect = residual[offset:offset + indices.size]
    slots = indices % 3 if "timesteps" in carry.variables.__metadata__[name].dims else None
    row = dict(name=name, shape=shape, scale=scale, offset=offset, size=indices.size,
               scaled_mode_squared_norm=float(np.vdot(coefficients, coefficients).real),
               scaled_residual_squared_norm=float(np.vdot(defect, defect).real))
    if slots is not None:
        row["history_slot_mode_squared_norms"] = [float(np.vdot(coefficients[slots == slot],
                                                               coefficients[slots == slot]).real)
                                                for slot in range(3)]
        row["history_slot_residual_squared_norms"] = [float(np.vdot(defect[slots == slot],
                                                                   defect[slots == slot]).real)
                                                    for slot in range(3)]
    report["fields"].append(row)
    arrays["indices_" + name] = indices
    offset += indices.size
assert offset == state.size
dt = settings["dt_mom"]
coriolis = float(np.asarray(carry.variables.coriolis_t)[2, 2])
drag = settings["r_ray"]
alpha, beta = 1.5 + settings["AB_eps"], .5 + settings["AB_eps"]
# Complex u+i*v has Coriolis tendency -i*f*(u+i*v). The second
# coordinate is dt_mom times the previous explicit tendency.
local = np.array([[1 - dt * drag - 1j * alpha * dt * coriolis, -beta],
                  [-1j * dt * coriolis, 0]])
values = np.linalg.eigvals(local)
report["local_rayleigh_coriolis_AB_model"] = dict(
    dt_mom=dt, coriolis=coriolis, drag=drag,
    eigenvalues=[dict(real=float(v.real), imag=float(v.imag), modulus=float(abs(v))) for v in values],
    scope="Local unstaggered explicit Coriolis/drag model. Pressure projection, spatial coupling and implicit viscosity are omitted; agreement is a preconditioner hypothesis, not mode identification or a stability proof.",
)
target = directory / "mode-layout.npz"
np.savez_compressed(target, **arrays)
report["layout_snapshot"] = reference(target)
report.update(status="measured", settings=settings,
              scope="Direct reconstruction of the saved fine equation from matching shape/mask metadata and its complete saved dynamic inputs. The root and complex candidate image are revalidated. Field contributions are in the original solver's scaled Euclidean coordinates; no changed derivative/stability gates or spectrum-coverage claim.")
save()
print(json.dumps(dict(seconds=report["seconds"], root_residual=report["root_residual"],
                      candidate=report["candidate"], fields=report["fields"])))
