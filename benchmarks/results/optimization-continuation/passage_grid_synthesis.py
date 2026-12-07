"""Refresh support and guarded costs without modifying numerical source files."""

import hashlib
import json
from pathlib import Path

from benchmarks.ad_demos.triage import audit


root = Path(__file__).resolve().parent
destination = root.parent.parent / "results/optimization-triage/assessment-passage-grid-oct27.json"
assert not destination.exists()
previous_path = root.parent / "optimization-triage/assessment-fixed-grid-reference-oct27.json"
previous = json.loads(previous_path.read_text())
report = audit(root.parent)
assert report["inventory"]["counts"] == previous["inventory"]["counts"]


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


records = {}
for name in ("fixed-grid-thirty-day-verification", "fixed-grid-ice-gate-verification",
             "passage-response-verification", "passage-response-startup-source-verification"):
    path = root / (name + ".json")
    record = json.loads(path.read_text())
    assert record["status"] == "passed"
    records[name] = dict(evidence=ref(path), status=record["status"], scope=record["scope"])
report["separate_grid_and_passage"] = dict(
    evidence=records, producer=ref(__file__), previous_audit=ref(previous_path),
    original_matrix_counts_unchanged=True,
    interpretation="Independent reconstruction passes do not convert failed worker checks into accepted scientific outcomes. These separate fixed-domain and passage configurations complete no additional original matrix cell.",
)
destination.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(counts=report["inventory"]["counts"], cost_hours=report["cost"]["recorded_worker_hours"])))
