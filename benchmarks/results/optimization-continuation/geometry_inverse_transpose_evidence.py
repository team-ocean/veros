"""Bind the failed inverse audit to its native-window localization evidence."""

from pathlib import Path
import hashlib
import json
import math

root = Path(__file__).resolve().parent
paths = [root / name for name in (
    "geometry-trajectory-deterministic-gpu-serial-compile/result.json",
    "geometry-trajectory-deterministic-gpu-serial-compile-guard.json",
    "geometry-inverse-transpose-localization-gpu/result.json",
    "geometry-inverse-transpose-contractions.json",
)]
case, guard, localization, contractions = [json.loads(path.read_text()) for path in paths]
output = root / "geometry-inverse-transpose-evidence.json"
assert not output.exists()


def check(reference):
    with Path(reference["path"]).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == reference["sha256"]


assert case["status"] == "error" and len(case["checks"]) == 7
assert [check["name"] for check in case["checks"] if not check["passed"]] == ["forward/reverse directional derivative"]
assert guard.get("status") is None and "stop_reason" not in guard
assert localization["status"] == contractions["status"] == "measured"
for reference in (localization["producer"], localization["parent"], contractions["producer"], contractions["parent"],
                  *[row["arrays"] for row in localization["tangents"]], *[row["arrays"] for row in localization["windows"]]):
    check(reference)
assert localization["parent"]["sha256"] == hashlib.sha256(paths[0].read_bytes()).hexdigest()
assert contractions["parent"]["sha256"] == hashlib.sha256(paths[2].read_bytes()).hexdigest()
comparison = case["checks"][3]["detail"]
assert comparison["rtol"] == 1e-5 and comparison["atol"] == 1e-9
assert comparison["actual"] == localization["jvp"] == contractions["loss_jvp"]
assert comparison["expected"] == localization["adjoint_contraction"] == contractions["loss_vjp"]
assert abs(comparison["actual"] - comparison["expected"]) > 1e-9 + 1e-5 * abs(comparison["expected"])
assert all(row["endpoint_bitwise_equal"] and row["endpoint_maximum_relative_error"] == 0 for row in contractions["windows"])
assert all(not row["transpose_matches"] for row in contractions["windows"])
assert contractions["control_pullback_matches"] and abs(contractions["control_pullback_difference"]) < 1e-12
gap = contractions["loss_vjp"] - contractions["loss_jvp"]
window_sum = math.fsum(row["difference"] for row in contractions["windows"])
assert abs(gap - window_sum) < 1e-12
report = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    failed_gate="forward/reverse directional derivative", original_rtol=1e-5, original_atol=1e-9,
    loss_jvp=contractions["loss_jvp"], loss_vjp=contractions["loss_vjp"], loss_transpose_gap=gap,
    window_transpose_gap_sum=window_sum, gap_accounting_residual=gap-window_sum,
    initial_control_pullback_difference=contractions["control_pullback_difference"],
    bitwise_endpoint_fields_per_window=[len(row["endpoint_comparisons"]) for row in localization["windows"]],
    new_ocean_steps=0, completed_case=False,
    scope="Verify the terminal full-case numerical failure and bind saved tangents, cotangents and contraction "
          "results. Window discrepancies account for the loss transpose gap; initial control contraction and "
          "checkpoint endpoint replay agree. This does not identify a unique timestep primitive or accept the case.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print("Verified native-window localization of the preserved transpose failure")
