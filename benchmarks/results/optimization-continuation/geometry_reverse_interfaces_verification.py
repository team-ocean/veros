"""Verify the controlled reverse-interface comparisons at the native failing state."""

from pathlib import Path
import hashlib
import json

import numpy as np

root = Path(__file__).resolve().parent
output = root / "geometry-reverse-interfaces-verification.json"
assert not output.exists()
names = (
    "geometry-native-step-salt-only-reverse-released-gpu/result",
    "geometry-native-step-salt-only-reverse-released-gpu-guard",
    "geometry-native-step-visible-reverse-released-gpu/result",
    "geometry-native-step-visible-reverse-released-gpu-guard",
    "geometry-native-step-full-scalar-reverse-gpu/result",
    "geometry-native-step-full-scalar-reverse-gpu-guard",
    "geometry-native-step-checkpoint-reverse-reserve-gpu/result",
    "geometry-native-step-input-fields-gpu/result",
    "geometry-native-step-salt-localization-unique-gpu/result",
    "geometry-native-step-salt-cell-finite-difference-gpu/result",
    "geometry-inverse-transpose-localization-gpu/result",
)
salt, salt_guard, visible, visible_guard, scalar, scalar_guard, checkpoint, fields, local, fd, localization = [
    json.loads((root / (name + ".json")).read_text()) for name in names
]


def verify(reference):
    with Path(reference["path"]).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == reference["sha256"]


for report in (salt, visible, scalar, checkpoint, fields, local, fd):
    verify(report["producer"])
    if "parent" in report:
        verify(report["parent"])
    for reference in report.get("input_evidence", []):
        verify(reference)
    for reference in report.get("interface_comparisons", []):
        verify(reference)
    for path, digest in report.get("provenance", {}).get("source_sha256", {}).items():
        if not path.endswith("/triage.py"):
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
for report, guard in ((salt, salt_guard), (visible, visible_guard), (scalar, scalar_guard)):
    assert report["status"] == "measured" and guard.get("status") is None and "stop_reason" not in guard
    assert guard["resource_budget"]["available_reserve_mib"] == 1500
    assert guard["resource_budget"]["process_memory_mib"] == 4000
    assert report["actual_step_rematerialization"] is True
    assert report["host_heap_environment"] == {"MALLOC_ARENA_MAX": "2", "MALLOC_TRIM_THRESHOLD_": "65536"}
    assert all(report["config"][key] == value for key, value in checkpoint["config"].items() if key != "artifact_directory")
assert salt["primal_bitwise_equal"] and scalar["primal_bitwise_equal"]
assert len(salt["primal_comparisons"]) == len(scalar["primal_comparisons"]) == 124
mode = visible["modes"][0]
assert len(visible["modes"]) == 1 and mode["mode"] == "visible_primal"
assert len(mode["primal_comparisons"]) == 124 and all(row["bitwise_equal"] for row in mode["primal_comparisons"])
assert all(row["bitwise_equal"] for row in salt["primal_comparisons"] + scalar["primal_comparisons"])
original = checkpoint["modes"][0]
for reference in (salt["gradient"], scalar["carry_gradient"], scalar["gradient"], mode["gradient"], original["gradient"]):
    verify(reference)
frame = next(row["arrays"] for row in localization["tangents"] if row["boundary"] == 0)
verify(frame)
index = tuple(local["selected"]["index"])
amplitude = local["selected"]["input_tangent"]
salt_field = next(row for row in fields["samples"] if row["field"] == "salt")
with np.load(original["gradient"]["path"]) as expected, np.load(mode["gradient"]["path"]) as actual, np.load(scalar["carry_gradient"]["path"]) as scalar_arrays:
    assert len(expected.files) == len(actual.files) == len(scalar_arrays.files) == 124
    assert all(actual[name].tobytes() == expected[name].tobytes() == scalar_arrays[name].tobytes() for name in expected.files)
    with np.load(frame["path"]) as initial:
        full = float(np.sum(np.asarray([np.sum(actual[name].astype(np.longdouble)*initial["tangent_"+name].astype(np.longdouble), dtype=np.longdouble) for name in actual.files], dtype=np.longdouble), dtype=np.longdouble))
        tangent_salt = initial["tangent_salt"]
    full_point = float(np.longdouble(actual["salt"][index])*np.longdouble(amplitude))
    with np.load(salt["gradient"]["path"]) as restricted:
        restricted_point = float(np.longdouble(restricted["salt"][index])*np.longdouble(amplitude))
        restricted_field = float(np.sum(restricted["salt"].astype(np.longdouble)*tangent_salt.astype(np.longdouble), dtype=np.longdouble))
        maximum_difference = float(np.max(abs(restricted["salt"]-expected["salt"])))
assert full == mode["contraction"] == scalar["full_physical_contraction"] == original["contraction"]
assert full_point == mode["cell_contraction"] == scalar["point_contraction"] == local["selected"]["saved_adjoint_contraction"]
assert restricted_point == salt["point_contraction"] == local["selected"]["jvp_contraction"] == fd["jvp_contraction"]
assert restricted_field == salt["full_salt_contraction"]
assert np.isclose(restricted_field, salt_field["jvp_contraction"], rtol=1e-5, atol=1e-9)
assert salt["point_transpose_matches"] and salt["full_salt_transpose_matches"]
assert not mode["transpose_matches"] and not mode["cell_transpose_matches"]
assert not scalar["full_physical_transpose_matches"] and not scalar["point_transpose_matches"]
assert maximum_difference == salt["original_salt_gradient_maximum_absolute_difference"]
assert all(row["matches_jvp"] and not row["matches_vjp"] for row in fd["samples"][-2:])
assert all(np.isfinite(value) for value in mode["parameter_gradients"].values())
assert all(np.isfinite(value) for value in scalar["parameter_gradients"].values())
result = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(root / (name + ".json")), sha256=hashlib.sha256((root / (name + ".json")).read_bytes()).hexdigest()) for name in names],
    native_primal_bitwise_fields=124, visible_and_full_scalar_gradient_match_original_fields=124,
    original_full_adjoint=full, original_cell_adjoint=full_point,
    restricted_salt_adjoint=restricted_field, restricted_cell_adjoint=restricted_point,
    restricted_salt_transpose_matches=True, restricted_cell_transpose_matches=True,
    visible_full_transpose_matches=False, full_scalar_transpose_matches=False,
    maximum_salt_gradient_difference=maximum_difference, selected_entry_fd_supports_restricted_reverse=True,
    production_change_adopted=False, original_full_gate_cleared=False, completed_case=False,
    scope="All three forms return exact native primals. Full-state visible-primal VJP and full-state scalar-objective "
          "gradient reproduce every byte of the failing checkpoint carry gradient. Restricting differentiation to "
          "salinity passes the physical-salinity ray and the independently FD-validated selected entry. Objective "
          "construction and primal materialization alone do not resolve the full-state failure. Different active "
          "input sets remain a controlled distinction; no unique primitive or production remedy is established.",
)
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: value for key, value in result.items() if key not in ("parents", "producer", "scope")}))
