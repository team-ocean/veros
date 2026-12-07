"""Bind the latest corrected-domain equilibrium attempts to retained state evidence."""

from pathlib import Path
import hashlib
import json

import numpy as np

from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).parent
output = root / "aligned-equilibrium-progress-current.json"
assert not output.exists()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


parent = root / "aligned-equilibrium-progress.json"
result = json.loads(parent.read_text())
assert result["status"] == "passed" and not result["state_gate"]["passed"]
result["parent"] = reference(parent)
result["producer"] = reference(Path(__file__))
for name in ("aligned-fine-equilibrium-continuity", "aligned-fine-equilibrium-anderson"):
    path = root / (name + ".json")
    report = json.loads(path.read_text())
    assert report["status"] == "measured" and not report["root_converged"]
    record = report.get("state_snapshot", (report.get("selected") or {}).get("snapshot"))
    snapshot = Path(record["path"])
    assert reference(snapshot)["sha256"] == record["sha256"]
    with np.load(snapshot) as data:
        residual = float(np.max(abs(data["mapped_state"] - data["state"])))
    assert residual == report["residual"]
    result["experiments"].append(dict(evidence=reference(path), residual=residual, state_gate_passed=False))
    if residual < result["state_gate"]["best_native_residual"]:
        result["state_gate"].update(best_native_residual=residual, verified_state=record)
    if name.endswith("anderson"):
        assert min(row["residual"] for row in report["iterations"]) == report["initial_residual"]
        result["anderson"] = dict(
            iterations=len(report["iterations"]),
            improved=False,
            new_ocean_operator_calls=report["new_ocean_operator_calls"],
        )
result["next_gate"] = (
    "Resolve the full native nonlinear state residual before corrected stability or sensitivity certification. "
    "Fresh-inverse line search, history/continuity projections and bounded Anderson acceleration have not "
    "cleared the original tolerance; repeating them without a new mechanism is unsupported."
)
write_result(output, result)
print(dict(status=result["status"], state_gate=result["state_gate"], anderson=result["anderson"]))
