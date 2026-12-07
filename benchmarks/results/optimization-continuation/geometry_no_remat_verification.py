"""Verify that disabling per-step rematerialization retains the native reverse failure."""

from pathlib import Path
import hashlib
import json

import numpy as np

root = Path(__file__).resolve().parent
output = root / "geometry-no-remat-verification.json"
assert not output.exists()
names = (
    "geometry-native-step-no-remat-jvp-gpu/result",
    "geometry-native-step-no-remat-jvp-gpu-guard",
    "geometry-native-step-no-remat-reverse-gpu/result",
    "geometry-native-step-no-remat-reverse-gpu-guard",
    "geometry-native-step-jvp-primal-gpu/result",
    "geometry-native-step-checkpoint-reverse-reserve-gpu/result",
    "geometry-native-pressure-capture-gpu/result",
    "geometry-native-step-salt-localization-unique-gpu/result",
    "geometry-inverse-transpose-localization-gpu/result",
)
jvp, jvp_guard, reverse, guard, old_jvp, old_reverse, capture, local, localization = [
    json.loads((root / (name + ".json")).read_text()) for name in names
]


def verify(reference):
    with Path(reference["path"]).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == reference["sha256"]


for report in (jvp, reverse, old_jvp, old_reverse, capture, local):
    verify(report["producer"])
    if "parent" in report:
        verify(report["parent"])
    for path, digest in report.get("provenance", {}).get("source_sha256", {}).items():
        if not path.endswith("/triage.py"):
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
assert jvp["status"] == reverse["status"] == "measured"
for report in (jvp, reverse):
    assert report["config"]["step_rematerialization"] is False
    assert report["actual_step_rematerialization"] is False
for resource in (jvp_guard, guard):
    assert resource.get("status") is None and "stop_reason" not in resource
    assert resource["resource_budget"]["available_reserve_mib"] == 1500
assert jvp["ordinary_original_bitwise_equal"] and jvp["full_tangent_original_bitwise_equal"]
assert jvp["cell_tangent_original_bitwise_equal"] and jvp["jvp_primal_bitwise_equal"]
assert len(jvp["cell_tangent_original_comparisons"]) == 124
assert all(row["bitwise_equal"] for row in jvp["cell_tangent_original_comparisons"])
for reference in (jvp["ordinary"], jvp["tangent"], old_jvp["tangent"]):
    verify(reference)
hashes = {row["field"]: row["ordinary_sha256"] for row in capture["endpoint_comparisons"]}
with np.load(jvp["ordinary"]["path"]) as arrays:
    assert all(hashlib.sha256(arrays[name].tobytes()).hexdigest() == digest for name, digest in hashes.items())
with np.load(jvp["tangent"]["path"]) as actual, np.load(old_jvp["tangent"]["path"]) as expected:
    assert len(actual.files) == len(expected.files) == 124
    assert all(actual[name].tobytes() == expected[name].tobytes() for name in actual.files)
assert len(reverse["modes"]) == 1
mode = reverse["modes"][0]
old_mode = old_reverse["modes"][0]
assert mode["mode"] == "checkpoint" and not mode["transpose_matches"] and not mode["cell_transpose_matches"]
for reference in (mode["gradient"], old_mode["gradient"]):
    verify(reference)
frame = next(row["arrays"] for row in localization["tangents"] if row["boundary"] == 0)
verify(frame)
with np.load(mode["gradient"]["path"]) as actual, np.load(old_mode["gradient"]["path"]) as expected, np.load(frame["path"]) as initial:
    assert len(actual.files) == len(expected.files) == 124
    assert all(actual[name].tobytes() == expected[name].tobytes() for name in actual.files)
    assert all(np.isfinite(actual[name]).all() for name in actual.files)
    full = float(np.sum(np.asarray([np.sum(actual[name].astype(np.longdouble)*initial["tangent_"+name].astype(np.longdouble), dtype=np.longdouble) for name in actual.files], dtype=np.longdouble), dtype=np.longdouble))
    cell = local["selected"]
    index = tuple(cell["index"])
    point = float(np.longdouble(actual["salt"][index])*np.longdouble(cell["input_tangent"]))
assert full == mode["contraction"] == old_mode["contraction"]
assert point == mode["cell_contraction"] == cell["saved_adjoint_contraction"]
assert jvp["jvp_contraction"] == old_jvp["jvp_contraction"]
assert jvp["cell_jvp_contraction"] == mode["cell_expected_jvp"] == cell["jvp_contraction"]
assert not np.isclose(full, jvp["jvp_contraction"], rtol=1e-5, atol=1e-9)
assert not np.isclose(point, jvp["cell_jvp_contraction"], rtol=1e-5, atol=1e-9)
result = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(root / (name + ".json")), sha256=hashlib.sha256((root / (name + ".json")).read_bytes()).hexdigest()) for name in names],
    step_rematerialization=False, native_ordinary_bitwise_fields=124, native_full_tangent_bitwise_fields=124,
    native_cell_tangent_bitwise_fields=124, original_carry_gradient_bitwise_fields=124,
    full_jvp_contraction=jvp["jvp_contraction"], full_adjoint_contraction=full,
    cell_jvp_contraction=jvp["cell_jvp_contraction"], cell_adjoint_contraction=point,
    full_transpose_matches=False, cell_transpose_matches=False,
    guarded_seconds=guard["resource_budget"]["seconds"], peak_process_tree_mib=guard["resource_budget"]["sampled_peak_process_tree_mib"],
    production_change_adopted=False, original_full_gate_cleared=False, completed_case=False,
    scope="The existing public per-step checkpoint=False option preserves the native ordinary state, full and "
          "selected-entry JVPs, and all saved carry-gradient bytes. Both strict transpose failures remain. "
          "Disabling per-step rematerialization is not a remedy on this tested configuration. No broader cause "
          "or full trajectory acceptance is established.",
)
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: value for key, value in result.items() if key not in ("parents", "producer", "scope")}))
