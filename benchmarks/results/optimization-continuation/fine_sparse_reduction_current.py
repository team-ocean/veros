"""Check the omitted histories of the 20224-coordinate current native map."""

from pathlib import Path
import hashlib
import json
import sys
import time

root = Path(__file__).parent
directory = root / "fine-sparse-reduction-current"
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
layout_parent = root / "fine-mode-layout/products.json"
layout = json.loads(layout_parent.read_text())
layout_path = Path(layout["layout_snapshot"]["path"])
assert reference(layout_path)["sha256"] == layout["layout_snapshot"]["sha256"]
with np.load(layout_path) as data:
    arrays = {name: data[name] for name in data.files}
core, embed, lift, kinematic_error, embedding = build(layout, arrays)
fields = {row["name"]: row for row in layout["fields"]}
report.update(layout_parent=reference(layout_parent), reduction_source=reference(root / "fine_sparse_coordinates.py"),
              full_dimension=state.size, reduced_dimension=core.size,
              inactive_checks=[], pressure_history_columns=[], image_checks=[])
assert core.size == 20224

def native(v):
    report["new_ocean_operator_calls"] += 1
    return np.asarray(adapter.product(state, inputs, v, zero))

rng = np.random.default_rng(1615)
w = fields["w"]
for trial in range(3):
    inactive = rng.normal(size=state.size)
    inactive[core] = 0
    inactive[w["offset"]:w["offset"]+w["size"]:3] = 0
    initial = np.linalg.norm(inactive)
    row = dict(trial=trial, retained_maxima=[])
    for power in range(3):
        inactive = native(inactive)
        maximum = float(np.max(abs(inactive[core])))
        row["retained_maxima"].append(maximum)
        assert maximum < 1e-11, row
    row["three_step_norm_ratio"] = float(np.linalg.norm(inactive) / initial)
    report["inactive_checks"].append(row)
    save()
    assert row["three_step_norm_ratio"] < 1e-12, row
# Every newly omitted previous-pressure coordinate is checked separately.
p = fields["psi"]
for index in range(p["size"] // 3):
    vector = np.zeros(state.size)
    vector[p["offset"] + 3*index + 1] = 1
    action = native(vector)
    maximum = float(np.max(abs(action[core])))
    report["pressure_history_columns"].append(maximum)
    assert maximum < 1e-12, (index, maximum)
    if index % 64 == 0:
        save()
for trial in range(3):
    action = native(rng.normal(size=state.size))
    defect = float(np.linalg.norm(kinematic_error(action)) / np.linalg.norm(action))
    report["image_checks"].append(dict(trial=trial, relative_kinematic_error=defect))
    assert defect < 1e-12, defect
report.update(status="passed", scope="Current native structural checks for the 20224-coordinate fixed-mixing basin map. Three independent omitted-history probes have no retained feedback and vanish after three applications; all 320 newly omitted previous-pressure basis columns have zero retained action. Three arbitrary full-state images satisfy continuity. Together with the source dependency structure these support a block-triangular history reduction; these sampled structural tests alone are not an eigenvalue computation or branch stability acceptance.")
save()
print(json.dumps(dict(status=report["status"], seconds=report["seconds"], calls=report["new_ocean_operator_calls"],
                      omitted_histories=report["inactive_checks"], pressure_columns=len(report["pressure_history_columns"]))))
