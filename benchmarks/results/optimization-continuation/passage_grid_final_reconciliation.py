"""Verify current support links while retaining historical document references."""

from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
output = root / "passage-grid-final-reconciliation.json"
assert not output.exists()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


index = Path("doc/paper/veros-experiment-evidence.json")
data = json.loads(index.read_text())
references = list(data["supporting_json_evidence"])
counts = {}
for row in data["cases"]:
    references.extend([row["selected_primary_report"], *row["linked_per_cell_json_evidence"]])
    name = row["draft_classification"]
    counts[name] = counts.get(name, 0) + 1
for item in references:
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
assert counts == data["draft_classification_counts"]
assert len(data["cases"]) == len({row["case"] for row in data["cases"]}) == 35
assert next(row for row in data["cases"] if row["case"] == "geometry_trajectory")["draft_classification"] == "verification_unresolved"
proofs = ["device-checkpoint-api-acceptance", "geometry-public-device-checkpoint-verification",
          "annual-pilot-final-verification", "fixed-grid-thirty-day-verification",
          "fixed-grid-ice-gate-verification", "passage-response-verification",
          "passage-response-startup-source-verification"]
historical_documents = []
for name in proofs:
    report = json.loads((root / (name + ".json")).read_text())
    assert report["status"] == "passed"
    for parent in report.get("parents", []):
        current = ref(parent["path"])
        if current["sha256"] == parent["sha256"]:
            continue
        assert Path(parent["path"]).resolve().is_relative_to(Path("doc").resolve()), parent["path"]
        historical_documents.append(dict(report=name, historical_reference=parent, current_document=current,
                                         scope="Earlier editable document snapshot; immutable numerical parents are checked separately."))
worker = json.loads((root / "passage-response-study-v2-gpu/result.json").read_text())
assert worker["stage"] == "complete" and worker["status"] == "measured"
assert [row["name"] for row in worker["checks"] if not row["passed"]] == ["fine spatial refinement", "coarse to fine realization"]
assert all(all(row["passed"]) for row in worker["FD"])
assert all(row["twenty_percent_change_gate"] for row in worker["finite_changes"])
audit = root.parent / "optimization-triage/assessment-passage-grid-oct27.json"
assessment = json.loads(audit.read_text())
assert assessment["separate_grid_and_passage"]["original_matrix_counts_unchanged"]
assert "42 passed in 1.20s" in (root / "passage-grid-evidence-tests.log").read_text()
documents = ["doc/design/optimization-completion-gates.md", "doc/design/optimization-implementation-plan.md",
             "doc/design/optimization-capabilities.md", "doc/design/geometry-study-specifications.md",
             "doc/design/optimization-continuation.md", "doc/paper/veros-experiments.md",
             "doc/paper/differentiable-ocean.md", "doc/paper/evidence-notes.md"]
result = dict(status="passed", producer=ref(__file__),
              parents=[ref(index), ref(audit)] + [ref(root / (name + ".json")) for name in proofs],
              current_linked_report_hashes_verified=len(references), case_count=35,
              original_inventory_counts_unchanged=True, draft_classification_counts=counts,
              historical_editable_document_references=historical_documents,
              retained_failed_scientific_gates=["thirty-day fixed-grid ordinary differences",
                                               "passage fine spatial refinement", "passage coarse/fine realization"],
              passage_tests=dict(passed=4, seconds=12.12, log=ref(root / "passage-response-startup-tests.log")),
              evidence_tests=dict(passed=42, seconds=1.20, log=ref(root / "passage-grid-evidence-tests.log")),
              documents=[ref(path) for path in documents],
              recorded_guarded_worker_hours=assessment["cost"]["recorded_worker_hours"], new_ocean_steps=0,
              scope="Current support links, immutable numerical parents and document reconciliation for bounded grid/passage investigations. Historical editable-document hashes remain historical. Scientific failures and unsupported global/noisy capabilities remain explicit; no additional original matrix completion.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status=result["status"], case_count=35, report_hashes_verified=len(references),
                     historical_document_references=len(historical_documents))))
