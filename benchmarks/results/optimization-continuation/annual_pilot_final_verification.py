"""Reconcile annual admission evidence, source compatibility and support status."""

import ast
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
output = root / "annual-pilot-final-verification.json"
assert not output.exists()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(path):
    return json.loads(Path(path).read_text())


proof_paths = [root / (name + ".json") for name in (
    "annual-physics-screen", "noisy-annual-preflight-verification", "noisy-annual-scale-verification")]
proofs = [read(path) for path in proof_paths]
for proof in proofs:
    assert proof["status"] == "passed"
    assert ref(proof["producer"]["path"])["sha256"] == proof["producer"]["sha256"]
assert proofs[1]["native_annual_transpose_passes"]
assert not proofs[1]["complete_profile_FD_admission_passes"]
assert not proofs[2]["numerical_inference_admission"]
assert not proofs[2]["noisy_fit_performed"]
assert all(row["prediction_error_noise_RMS"] <= 0.25 for row in proofs[2]["finite_prior_checks"])
compatibility_path = root / "annual-pilot-index-source-compatibility.json"
compatibility = read(compatibility_path)
before_path, after_path = [Path(compatibility[key]["path"]) for key in ("before", "after")]
for key, path in (("before", before_path), ("after", after_path)):
    assert ref(path)["sha256"] == compatibility[key]["sha256"]
removed = []


class RestoreIndex(ast.NodeTransformer):
    def visit_Tuple(self, node):
        self.generic_visit(node)
        keep = []
        for item in node.elts:
            if (isinstance(item, ast.Tuple) and len(item.elts) == 2
                    and all(isinstance(value, ast.Constant) and isinstance(value.value, str) for value in item.elts)
                    and item.elts[0].value in compatibility["index_entries"]):
                removed.append(item.elts[0].value)
            else:
                keep.append(item)
        node.elts = keep
        return node


assert ast.dump(ast.parse(before_path.read_text())) == ast.dump(RestoreIndex().visit(ast.parse(after_path.read_text())))
assert len(removed) == 7 and sorted(removed) == compatibility["index_entries"]
worker_paths = [root / name / "result.json" for name in (
    "noisy-annual-fixed-preflight-gpu", "noisy-annual-fixed-scale-probe-gpu")]
for path in worker_paths:
    worker = read(path)
    assert worker["status"] == "failed"
    assert worker["provenance"]["source_sha256"]["benchmarks/ad_demos/triage.py"] == ref(before_path)["sha256"]
    for name, digest in worker["provenance"]["source_sha256"].items():
        if name != "benchmarks/ad_demos/triage.py":
            assert ref(name)["sha256"] == digest
index_path = Path("doc/paper/veros-experiment-evidence.json")
index = read(index_path)
linked = index["supporting_json_evidence"] + [item for case in index["cases"] for item in case["linked_per_cell_json_evidence"]]
for item in linked:
    assert ref(item["path"])["sha256"] == item["sha256"]
audit_path = root.parent / "optimization-triage/assessment-annual-pilot-oct27.json"
audit = read(audit_path)
assert audit["inventory"]["counts"] == index["original_inventory_counts"]
assert len(index["cases"]) == 35
assert not audit["noisy_annual_scale_verification"]["numerical_inference_admission"]
test_log = root / "annual-pilot-triage-regressions.log"
assert "42 passed in 1.01s" in test_log.read_text()
guards = [root / (name + "-guard.json") for name in (
    "noisy-annual-fixed-preflight-gpu", "noisy-annual-fixed-scale-probe-gpu")]
seconds = sum(read(path)["resource_budget"]["seconds"] for path in guards)
result = dict(status="passed", producer=ref(__file__),
              parents=[ref(path) for path in [*proof_paths, *worker_paths, *guards, compatibility_path,
                                            index_path, audit_path, test_log]],
              source_index_only_change_verified=True, all_linked_report_hashes_verified=len(linked),
              original_matrix_classifications_unchanged=True, noisy_inference_delivered=False,
              annual_pilot_decision="deferred at numerical admission, with all failed gates retained",
              new_guarded_worker_seconds=seconds, targeted_test_passes=42, new_ocean_steps=0)
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status="passed", worker_seconds=seconds, targeted_test_passes=42)))
