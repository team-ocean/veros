"""Independently reconstruct the native reverse execution comparisons."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

root = Path(__file__).resolve().parent
output = root / "geometry-backend-execution-verification.json"
assert not output.exists(), "Preserve earlier verification"
started = time.perf_counter()
names = (
    "geometry-native-step-backend-opt0-jvp-gpu/result",
    "geometry-native-step-backend-opt0-reverse-released-gpu/result",
    "geometry-native-step-backend-opt0-reverse-released-gpu-guard",
    "geometry-native-step-full-scalar-salt-output-gpu/result",
    "geometry-native-step-full-scalar-salt-output-gpu-guard",
    "geometry-native-step-tracers-parameters-gpu/result",
    "geometry-native-step-tracers-parameters-gpu-guard",
    "geometry-native-step-input-fields-gpu/result",
    "geometry-native-step-checkpoint-reverse-reserve-gpu/result",
    "geometry-inverse-transpose-localization-gpu/result",
    "geometry-native-step-salt-localization-unique-gpu/result",
    "geometry-native-step-salt-cell-finite-difference-gpu/result",
    "geometry-native-pressure-capture-gpu/result",
    "geometry-native-step-jvp-primal-gpu/result",
)
reports = [json.loads((root / (name + ".json")).read_text()) for name in names]
forward, reverse, reverse_guard, projected, projected_guard, tracers, tracers_guard, fields, original, localization, cell, fd, capture, native = reports


def reference(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=str(path), sha256=digest)


def verify(item):
    assert reference(Path(item["path"]))["sha256"] == item["sha256"], item["path"]


for report in (forward, reverse, projected, tracers, fields, original, cell, fd):
    assert report["status"] == "measured"
    verify(report["producer"])
    verify(report["parent"])
    for item in report.get("input_evidence", []) + report.get("interface_comparisons", []):
        verify(item)
    for path, digest in report["provenance"]["source_sha256"].items():
        if not path.endswith("/triage.py"):
            assert reference(Path(path))["sha256"] == digest, path
    assert report["provenance"]["versions"] == original["provenance"]["versions"]
    assert report["provenance"]["native_extensions"] == original["provenance"]["native_extensions"]

for guard in (reverse_guard, projected_guard, tracers_guard):
    assert guard.get("status") is None and "stop_reason" not in guard
    assert guard["resource_budget"]["available_reserve_mib"] == 1500
    assert guard["resource_budget"]["process_memory_mib"] == 4000

for key, value in original["config"].items():
    if key != "artifact_directory":
        assert projected["config"][key] == tracers["config"][key] == value
    if key not in ("artifact_directory", "xla_flags", "execution_variant"):
        assert forward["config"][key] == reverse["config"][key] == value
assert forward["config"]["xla_flags"] == reverse["config"]["xla_flags"] == original["config"]["xla_flags"] + " --xla_backend_optimization_level=0"
verify(reverse["native_jvp"])
assert reverse["native_jvp"]["sha256"] == reference(root / (names[0] + ".json"))["sha256"]

frame = next(row["arrays"] for row in localization["tangents"] if row["boundary"] == 0)
seed = next(row["arrays"] for row in localization["windows"] if row["start"] == 0)
for item in (frame, seed, forward["ordinary"], forward["tangent"], native["tangent"], reverse["modes"][0]["gradient"], original["modes"][0]["gradient"], projected["gradient"], tracers["trials"][0]["gradient"]):
    verify(item)

primal_hashes = {row["field"]: row["ordinary_sha256"] for row in capture["endpoint_comparisons"]}
with np.load(forward["ordinary"]["path"]) as arrays:
    assert len(primal_hashes) == 124
    for name, digest in primal_hashes.items():
        assert hashlib.sha256(arrays[name].tobytes()).hexdigest() == digest, name
with np.load(forward["tangent"]["path"]) as actual, np.load(native["tangent"]["path"]) as expected, np.load(seed["path"]) as seeds:
    assert len(actual.files) == len(expected.files) == 124
    tangent_terms = []
    for name in actual.files:
        assert actual[name].tobytes() == expected[name].tobytes(), name
        tangent_terms.append(np.sum(actual[name].astype(np.longdouble) * seeds["terminal_" + name].astype(np.longdouble), dtype=np.longdouble))
jvp = float(np.sum(tangent_terms, dtype=np.longdouble))
assert jvp == forward["jvp_contraction"] == reverse["jvp_contraction"]

index = tuple(cell["selected"]["index"])
amplitude = cell["selected"]["input_tangent"]
rtol, atol = fields["original_rtol"], fields["original_atol"]
assert (rtol, atol) == (1e-5, 1e-9)
rows, changed = [], []
with np.load(reverse["modes"][0]["gradient"]["path"]) as good, np.load(original["modes"][0]["gradient"]["path"]) as bad, np.load(frame["path"]) as inputs:
    assert set(good.files) == set(bad.files) == set(primal_hashes)
    terms, old_terms = [], []
    for name in good.files:
        new, old, direction = good[name], bad[name], inputs["tangent_" + name]
        assert np.isfinite(new).all() and np.isfinite(old).all()
        terms.append(np.sum(new.astype(np.longdouble) * direction.astype(np.longdouble), dtype=np.longdouble))
        old_terms.append(np.sum(old.astype(np.longdouble) * direction.astype(np.longdouble), dtype=np.longdouble))
        if new.tobytes() != old.tobytes():
            changed.append(dict(field=name, maximum_absolute_difference=float(np.max(abs(new - old)))))
    for sample in fields["samples"]:
        name = sample["field"]
        value = float(np.sum(good[name].astype(np.longdouble) * inputs["tangent_" + name].astype(np.longdouble), dtype=np.longdouble))
        rows.append(dict(field=name, jvp=sample["jvp_contraction"], backend_opt0_adjoint=value, original_adjoint=sample["saved_adjoint_contraction"], passes=bool(np.isclose(value, sample["jvp_contraction"], rtol=rtol, atol=atol))))
    point = float(np.longdouble(good["salt"][index]) * np.longdouble(amplitude))
    with np.load(projected["gradient"]["path"]) as retained, np.load(tracers["trials"][0]["gradient"]["path"]) as restricted:
        salt_projection_bitwise = good["salt"].tobytes() == retained["salt"].tobytes() == restricted["salt"].tobytes()
        salt_projection_maximum_difference = float(np.max(abs(good["salt"] - retained["salt"])))
full = float(np.sum(terms, dtype=np.longdouble))
old_full = float(np.sum(old_terms, dtype=np.longdouble))
assert len(rows) == 21 and all(row["passes"] for row in rows)
assert np.isclose(full, jvp, rtol=rtol, atol=atol)
assert not np.isclose(old_full, jvp, rtol=rtol, atol=atol)
assert point == cell["selected"]["jvp_contraction"] == fd["jvp_contraction"]
assert full == reverse["modes"][0]["contraction"]
assert all(row["matches_jvp"] and not row["matches_vjp"] for row in fd["samples"][-2:])
assert projected["gradient_inputs"] == "full_carry_and_parameters"
assert projected["retained_gradient_outputs"] == ["salt"]
assert projected["primal_bitwise_equal"] and len(projected["primal_comparisons"]) == 124
assert all(row["bitwise_equal"] for row in projected["primal_comparisons"])
assert salt_projection_bitwise
result = dict(
    status="passed", producer=reference(Path(__file__).resolve()),
    parents=[reference(root / (name + ".json")) for name in names],
    original_rtol=rtol, original_atol=atol,
    primal_bitwise_fields=124, tangent_bitwise_fields=124,
    native_jvp=jvp, original_full_adjoint=old_full, backend_opt0_full_adjoint=full,
    selected_entry_adjoint=point, field_comparisons=rows, changed_gradient_fields=changed,
    projected_and_restricted_salt_bitwise_equal=salt_projection_bitwise,
    projected_salt_maximum_difference=salt_projection_maximum_difference,
    scope="Disabling backend optimization preserves the native primal and tangent and repairs the measured full-state reverse contraction, all 21 active-field rays, and the independently FD-validated salinity entry. With the original backend, retaining only salinity from a full-input gradient gives the same salinity array. These execution-dependent results do not identify a unique compiler pass, certify all Jacobian entries, or establish checkpoint-window or scientific-objective correctness.",
    new_ocean_steps=0, production_change_adopted=False,
    original_full_gate_cleared=False, completed_case=False,
    verification_seconds=time.perf_counter() - started,
)
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: value for key, value in result.items() if key not in ("parents", "producer", "field_comparisons", "changed_gradient_fields", "scope")}))
