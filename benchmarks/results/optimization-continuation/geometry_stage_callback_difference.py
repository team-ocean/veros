"""Quantify the rejected stage instrumentation's retained EKE tangent change."""

from pathlib import Path
import hashlib
import json

import numpy as np

root = Path(__file__).resolve().parent
parent_path = root / "geometry-native-stage-callback-gpu/result.json"
parent = json.loads(parent_path.read_text())
native_path = root / "geometry-native-step-jvp-primal-gpu/result.json"
native = json.loads(native_path.read_text())
localization_path = root / "geometry-inverse-transpose-localization-gpu/result.json"
localization = json.loads(localization_path.read_text())
output = root / "geometry-stage-callback-difference.json"
assert not output.exists()
assert parent["status"] == native["status"] == "measured"
assert not parent["primal_bitwise_equal"] and not parent["tangent_bitwise_equal"]
assert [row["field"] for row in parent["final_primal_comparisons"] if not row["bitwise_equal"]] == ["P_diss_iso", "eke"]
assert [row["field"] for row in parent["final_tangent_comparisons"] if not row["bitwise_equal"]] == ["eke"]
snapshot = next(row["arrays"] for row in parent["stages"] if row["stage"] == "vertical_velocity")
window = next(row["arrays"] for row in localization["windows"] if row["start"] == 0)
for reference in (snapshot, native["tangent"], window, parent["producer"], native["producer"]):
    with Path(reference["path"]).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == reference["sha256"]
with np.load(snapshot["path"]) as observed, np.load(native["tangent"]["path"]) as original, np.load(window["path"]) as seeds:
    actual = observed["tangent_eke"].astype(np.longdouble)
    expected = original["eke"].astype(np.longdouble)
    delta = actual - expected
    seed = seeds["terminal_eke"].astype(np.longdouble)
    gap = np.sum(seed * delta, dtype=np.longdouble)
    rows = []
    for slot in range(delta.shape[-1]):
        difference = delta[..., slot]
        reference = expected[..., slot]
        rows.append(dict(slot=slot, differing_coordinates=int(np.count_nonzero(difference)),
                         maximum_absolute_difference=float(np.max(abs(difference))),
                         relative_l2_difference=float(np.sqrt(np.sum(difference**2, dtype=np.longdouble) / max(np.sum(reference**2, dtype=np.longdouble), np.longdouble("1e-300")))),
                         cotangent_contraction_difference=float(np.sum(seed[..., slot] * difference, dtype=np.longdouble))))
    maximum = tuple(int(value) for value in np.unravel_index(np.argmax(abs(delta)), delta.shape))
report = dict(
    status="measured", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
             for path in (parent_path, native_path, localization_path)],
    arrays=[snapshot, native["tangent"], window], differing_final_primal_fields=["P_diss_iso", "eke"],
    differing_final_tangent_fields=["eke"], eke_shape=list(delta.shape), slots=rows,
    largest_difference_coordinate=list(maximum), largest_absolute_difference=float(abs(delta[maximum])),
    native_tangent_at_largest_difference=float(expected[maximum]), instrumented_tangent_at_largest_difference=float(actual[maximum]),
    retained_eke_cotangent_contraction_difference=float(gap), native_timestep_contraction=native["jvp_contraction"],
    native_endpoint_parity_passed=False, native_stage_reverse_admitted=False, new_ocean_steps=0, completed_case=False,
    scope="Compare the rejected instrumentation's retained post-vertical-velocity EKE tangent with the original "
          "native final EKE tangent, separately for all three history slots. The native tail changes clock/index "
          "metadata and diagnoses bolus streamfunctions; the reported EKE array is retained. This is an "
          "instrumentation-sensitivity diagnosis, not accepted native stage data, a unique cause of the original "
          "trajectory discrepancy, or a relaxed bitwise gate.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print("Retained EKE tangent gap", report["retained_eke_cotangent_contraction_difference"])
