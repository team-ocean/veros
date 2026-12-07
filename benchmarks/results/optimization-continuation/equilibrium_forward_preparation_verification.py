"""Reconstruct steady-map preparation residuals and energy signs from saved arrays."""

from pathlib import Path
import hashlib
import json
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
parent_path = root / "global-equilibrium-forward-preparation-deterministic-gpu/result.json"
output = root / "equilibrium-forward-preparation-verification.json"
assert not output.exists()
parent = json.loads(parent_path.read_text())
assert parent["status"] == "measured" and not parent["completed_case"]
started = time.perf_counter()
for reference in (parent["producer"], parent["restart"], *parent["parents"]):
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
partition_path = root / "global-seasonal-residual-fields.json"
partition = json.loads(partition_path.read_text())
assert parent["original_state_tolerance"] == 1e-11
assert parent["ordinary_maps"] == parent["samples"][-1]["iteration"] + 2
last_iteration = parent["samples"][-1]["iteration"]
assert 0 <= last_iteration <= parent["planned_additional_maps"] == 3600
expected_iterations = [iteration for iteration in parent["checkpoint_iterations"] if iteration <= last_iteration]
if last_iteration not in expected_iterations:
    expected_iterations.append(last_iteration)
assert [row["iteration"] for row in parent["samples"]] == expected_iterations
assert parent["state_gate_passed"] or last_iteration == 3600
with zipfile.ZipFile(parent["provenance"]["source_snapshot"]) as archive:
    for name, digest in parent["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
rows = []
with np.load(parent["restart"]["path"]) as data:
    initial, inputs = data["state"], data["inputs"]
for sample in parent["samples"]:
    reference = sample["packed_state"]
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
    with np.load(reference["path"]) as data:
        state, value = data["state"], data["value"]
        assert np.array_equal(data["inputs"], inputs)
    assert state.shape == value.shape == (2332800,)
    assert np.isfinite(state).all() and np.isfinite(value).all()
    if sample["iteration"] == 0:
        assert np.array_equal(state, initial)
    residual = float(np.max(abs(value - state)))
    assert residual == sample["residual"]
    row = dict(iteration=sample["iteration"], residual=residual, fields=[], packed_history_energy_signs={})
    offset = 0
    for field, measured in zip(partition["fields"], sample["fields"], strict=True):
        count, name = field["coordinates"], field["field"]
        a, b = state[offset:offset + count], value[offset:offset + count]
        error = float(np.max(abs(b - a)))
        assert measured["field"] == name
        assert error == measured["maximum_scaled_residual"]
        assert error * field["physical_scale"] == measured["maximum_physical_residual"]
        row["fields"].append(dict(field=name, maximum_scaled_residual=error))
        if name in ("tke", "eke"):
            row["packed_history_energy_signs"][name] = dict(
                minimum=float(np.min(a)) * field["physical_scale"], negative_coordinates=int(np.count_nonzero(a < 0)))
        offset += count
    assert offset == state.size
    rows.append(row)
assert parent["state_gate_passed"] == (rows[-1]["residual"] <= 1e-11)
report = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    rows=rows, ordinary_maps=parent["ordinary_maps"], state_gate_passed=parent["state_gate_passed"],
    new_ocean_steps=0, completed_case=False, seconds=time.perf_counter() - started,
    scope="Independent saved-array reconstruction of all sixteen field residuals and input preservation at each "
          "recorded checkpoint. Energy signs include all packed prognostic history coordinates; no budget or "
          "positivity acceptance is inferred. Does not independently replay the ocean maps, establish stability, "
          "validate an implicit derivative, or promote the case.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print("Verified", len(rows), "preparation checkpoints; final residual", rows[-1]["residual"])
