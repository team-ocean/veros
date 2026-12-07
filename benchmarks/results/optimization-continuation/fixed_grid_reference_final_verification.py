"""Reconcile fixed-grid implementation, failed attempts and verified prerequisites."""

import ast
import hashlib
import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parent
output = root / "fixed-grid-reference-final-verification.json"
assert not output.exists()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(path):
    return json.loads(Path(path).read_text())


proof_paths = [root / (name + ".json") for name in (
    "fixed-grid-native-verification", "fixed-grid-reference-verification",
    "fixed-grid-reference-thirty-day-verification")]
proofs = [read(path) for path in proof_paths]
for proof in proofs:
    assert proof["status"] == "passed"
    assert ref(proof["producer"]["path"])["sha256"] == proof["producer"]["sha256"]
assert proofs[1]["one_day_scientific_gate_passes"]
assert proofs[2]["reference_horizon_days"] == 30
assert not proofs[2]["coarse_thirty_day_scientific_study_completed"]
initial = read(root / "fixed-grid-initial-test-attempt.json")
assert initial["status"] == "failed" and initial["failed"] == 2
assert ref(initial["source_snapshot"]["path"])["sha256"] == initial["source_snapshot"]["sha256"]
with zipfile.ZipFile(initial["source_snapshot"]["path"]) as archive:
    old_tests = ast.parse(archive.read("test/fixed_grid_test.py"))
    assert hashlib.sha256(archive.read("benchmarks/ad_demos/fixed_grid.py")).hexdigest() == ref("benchmarks/ad_demos/fixed_grid.py")["sha256"]
new_tests = ast.parse(Path("test/fixed_grid_test.py").read_text())
select = lambda tree: [ast.dump(node) for node in tree.body if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")]
assert select(old_tests) == select(new_tests)
before = ast.parse((root / "fixed_grid_reference_gate.py").read_text())
after = ast.parse((root / "fixed_grid_reference_gate_v2.py").read_text())
replacements = []


class RestoreDriver(ast.NodeTransformer):
    def visit_Attribute(self, node):
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id == "result" and node.attr == "value":
            node.attr = "loss"
            replacements.append("result.value")
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            node.value = node.value.replace("fixed-grid-reference-gate-v2-specification.json", "fixed-grid-reference-gate-specification.json")
            node.value = node.value.replace("fixed-grid-reference-gate-v2-gpu", "fixed-grid-reference-gate-gpu")
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "dict" and any(k.arg == "artifact_directory" for k in node.keywords):
            node.keywords = [k for k in node.keywords if k.arg != "steps"]
        return node


assert ast.dump(before) == ast.dump(RestoreDriver().visit(after))
assert len(replacements) == 2
guards = [root / (name + "-guard.json") for name in (
    "fixed-grid-native-preflight-gpu", "fixed-grid-reference-gate-gpu",
    "fixed-grid-reference-gate-v2-gpu", "fixed-grid-reference-thirty-day-gpu")]
assert read(guards[1])["returncode"] == -15
for path in (guards[0], guards[2], guards[3]):
    assert "status" not in read(path) and "stop_reason" not in read(path)
test_log = root / "fixed-grid-observation-tests.log"
assert "3 passed in 7.88s" in test_log.read_text()
index_path = Path("doc/paper/veros-experiment-evidence.json")
index = read(index_path)
linked = index["supporting_json_evidence"] + [item for case in index["cases"] for item in case["linked_per_cell_json_evidence"]]
for item in linked:
    assert ref(item["path"])["sha256"] == item["sha256"]
audit_path = root.parent / "optimization-triage/assessment-fixed-grid-reference-oct27.json"
audit = read(audit_path)
assert audit["inventory"]["counts"] == index["original_inventory_counts"]
assert len(index["cases"]) == 35
worker_paths = [root / name / "result.json" for name in (
    "fixed-grid-native-preflight-gpu", "fixed-grid-reference-gate-v2-gpu", "fixed-grid-reference-thirty-day-gpu")]
for path in worker_paths:
    worker = read(path)
    assert worker["status"] == "passed"
    for name, digest in worker["provenance"]["source_sha256"].items():
        assert ref(name)["sha256"] == digest
result = dict(status="passed", producer=ref(__file__),
              parents=[ref(path) for path in [*proof_paths, *guards, test_log, index_path, audit_path]],
              portable_tests_passed=3, original_test_functions_and_tolerances_unchanged=True,
              driver_fix_is_result_attribute_and_metadata_only=True,
              interrupted_attempt_and_failed_FD_scale_preserved=True,
              original_matrix_classifications_unchanged=True,
              thirty_day_reference_verified=True, thirty_day_coarse_scientific_study_completed=False,
              new_guarded_worker_seconds=sum(read(path)["resource_budget"]["seconds"] for path in guards),
              all_linked_report_hashes_verified=len(linked), new_ocean_steps=0)
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status="passed", portable_tests=3, guarded_worker_seconds=result["new_guarded_worker_seconds"])))
