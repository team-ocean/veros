"""Verify the completed staged reverse against the native single-entry counterexample."""

from pathlib import Path
import hashlib
import json

import numpy as np

root = Path(__file__).resolve().parent
output = root / "geometry-suffix-reverse-verification.json"
assert not output.exists()
names = (
    "geometry-salt-cell-verification",
    "geometry-native-thermo-suffix-salt-reverse-released-gpu/result",
    "geometry-native-thermo-suffix-salt-reverse-released-gpu-guard",
    "geometry-native-thermo-suffix-propagated-salt-gpu/result",
    "geometry-native-step-salt-localization-unique-gpu/result",
    "geometry-native-step-salt-cell-finite-difference-gpu/result",
)
reports = [json.loads((root / (name + ".json")).read_text()) for name in names]
cell, reverse, guard, forward, localization, fd = reports


def verify(reference):
    with Path(reference["path"]).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == reference["sha256"]


for report in (cell, reverse, forward, localization, fd):
    verify(report["producer"])
    if "parent" in report:
        verify(report["parent"])
    for path, digest in report.get("provenance", {}).get("source_sha256", {}).items():
        if not path.endswith("/triage.py"):
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
assert cell["status"] == "passed" and cell["selected_transpose_matches"] is False
assert reverse["status"] == "measured" and reverse["phase"] == "complete"
assert guard.get("status") is None and "stop_reason" not in guard
assert guard["resource_budget"]["available_reserve_mib"] == 1500
assert guard["resource_budget"]["process_memory_mib"] == 4000
assert reverse["host_heap_environment"] == {"MALLOC_ARENA_MAX": "2", "MALLOC_TRIM_THRESHOLD_": "65536"}
verify(reverse["forward_verified_suffix"])
verify(reverse["previous_guard"])
assert reverse["forward_verified_suffix"]["sha256"] == hashlib.sha256((root / (names[3] + ".json")).read_bytes()).hexdigest()
assert all(forward["config"][key] == value for key, value in reverse["config"].items() if key != "artifact_directory")
for key in ("ordinary_bitwise_equal", "prefix_primal_bitwise_equal", "jvp_primal_bitwise_equal", "tangent_bitwise_equal"):
    assert forward[key]
assert forward["prefix_nonzero_tangent_fields"] == ["salt"]
for key in ("original_source", "suffix_source", "helper"):
    verify(reverse["suffix_override"][key])
    assert reverse["suffix_override"][key]["sha256"] == forward["suffix_override"][key]["sha256"]
assert reverse["suffix_override"]["adopted"] is False
assert reverse["original_rtol"] == 1e-5 and reverse["original_atol"] == 1e-9
selected = localization["selected"]
index = tuple(selected["index"])
amplitude = selected["input_tangent"]
assert list(index) == reverse["selected_index"] == cell["selected_index"]
assert reverse["input_tangent"] == amplitude
verify(reverse["gradient"])
with np.load(reverse["gradient"]["path"]) as arrays:
    assert arrays.files == ["salt"] and np.isfinite(arrays["salt"]).all()
    contraction = float(np.longdouble(arrays["salt"][index])*np.longdouble(amplitude))
assert contraction == reverse["adjoint_contraction"]
assert contraction == reverse["expected_jvp"] == forward["jvp_contraction"] == selected["jvp_contraction"]
assert contraction == fd["jvp_contraction"] == cell["selected_jvp_contraction"]
assert reverse["transpose_matches"] and np.isclose(contraction, reverse["expected_jvp"], rtol=1e-5, atol=1e-9)
original = reverse["original_checkpoint_contraction"]
assert original == selected["saved_adjoint_contraction"] == fd["adjoint_contraction"]
assert not np.isclose(original, contraction, rtol=1e-5, atol=1e-9)
assert all(row["matches_jvp"] and not row["matches_vjp"] for row in fd["samples"][-2:])
assert reverse["original_full_gate_cleared"] is False
result = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(root / (name + ".json")), sha256=hashlib.sha256((root / (name + ".json")).read_bytes()).hexdigest()) for name in names],
    selected_index=list(index), staged_adjoint_contraction=contraction, native_jvp_contraction=reverse["expected_jvp"],
    original_checkpoint_contraction=original, staged_transpose_matches=True, original_checkpoint_transpose_matches=False,
    original_rtol=1e-5, original_atol=1e-9, fd_supports_staged_reverse=True,
    native_suffix_primal_and_tangent_bitwise_equal=True, prefix_nonzero_tangent_fields=["salt"],
    guarded_seconds=guard["resource_budget"]["seconds"], peak_process_tree_mib=guard["resource_budget"]["sampled_peak_process_tree_mib"],
    production_change_adopted=False, original_full_gate_cleared=False, completed_case=False,
    scope="The forward-verified native suffix reverse matches the selected deep-salinity native JVP and its "
          "ordinary FD plateau. The original full-step checkpoint gradient still fails. Fresh-process execution, "
          "heap controls and improved shared memory permit completion; their individual effects are not separated. "
          "This supports an execution/factorization investigation, not a unique compiler cause, general suffix "
          "Jacobian, production remedy or complete trajectory acceptance.",
)
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: value for key, value in result.items() if key not in ("parents", "producer", "scope")}))
