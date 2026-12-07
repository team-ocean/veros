"""Bind the published support baseline to current regressions and saved evidence."""

import ast
import copy
import hashlib
import json
from pathlib import Path
import zipfile


root = Path(__file__).resolve().parent
output = root / "plan-baseline-publication.json"
assert not output.exists()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def check(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]


run_path = root / "plan-baseline-revalidation-v2/result.json"
run = json.loads(run_path.read_text())
assert run["status"] == "passed"
check(run["producer"])
check(run["specification"])
counts = dict(support=64, checkpoint=24, native=5)
for suite in run["suites"]:
    check(suite["report"])
    assert f"{counts[suite['suite']]} passed" in Path(suite["report"]["path"]).with_suffix(".log").read_text()
native_path = root / "plan-baseline-revalidation-v2/native-artifacts/test_full_native_reverse_match0/native-reverse.json"
native = json.loads(native_path.read_text())
previous_path = root / "device-api-regression-artifacts/test_full_native_reverse_match0/native-reverse.json"
previous = json.loads(previous_path.read_text())
assert native["status"] == "passed"
assert native["samples"] == previous["samples"]
assert native["provenance"]["versions"] == previous["provenance"]["versions"]
assert native["provenance"]["native_extensions"] == previous["provenance"]["native_extensions"]
assert native["differentiated_floating_carry_fields"] == 124
assert native["reverse_compiler_options"] == {"xla_backend_optimization_level": 0}
assert native["checkpoint_statistics"]["ram_storage_platform"] == "gpu"
sources = native["provenance"]["source_sha256"]
with zipfile.ZipFile(native["provenance"]["source_snapshot"]) as archive:
    assert set(archive.namelist()) == set(sources)
    for name, digest in sources.items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        assert ref(name)["sha256"] == digest

# The only changed preexisting module indexes supplementary reports.
old_sources = previous["provenance"]["source_sha256"]
changed = [name for name, digest in old_sources.items() if sources[name] != digest]
assert changed == ["benchmarks/ad_demos/triage.py"], changed
with zipfile.ZipFile(previous["provenance"]["source_snapshot"]) as archive:
    before = ast.parse(archive.read(changed[0]))
after = ast.parse(Path(changed[0]).read_text())
restored = copy.deepcopy(after)
old_audit = next(node for node in before.body if isinstance(node, ast.FunctionDef) and node.name == "audit")
new_audit = next(node for node in restored.body if isinstance(node, ast.FunctionDef) and node.name == "audit")
old_loop = next(node for node in old_audit.body if isinstance(node, ast.For) and ast.unparse(node.target) == "(key, name)")
new_loop = next(node for node in new_audit.body if isinstance(node, ast.For) and ast.unparse(node.target) == "(key, name)")
assert isinstance(old_loop.iter, ast.Tuple) and isinstance(new_loop.iter, ast.Tuple)
old_entries = [ast.dump(node) for node in old_loop.iter.elts]
kept = [node for node in new_loop.iter.elts if ast.dump(node) in old_entries]
assert [ast.dump(node) for node in kept] == old_entries
added_evidence_entries = len(new_loop.iter.elts) - len(kept)
new_loop.iter = copy.deepcopy(old_loop.iter)
assert ast.dump(before) == ast.dump(restored)

index_path = Path("doc/paper/veros-experiment-evidence.json")
index = json.loads(index_path.read_text())
references = list(index["supporting_json_evidence"])
for case in index["cases"]:
    references.extend([case["selected_primary_report"], *case["linked_per_cell_json_evidence"]])
for item in references:
    check(item)
assert len(index["cases"]) == len({row["case"] for row in index["cases"]}) == 35
assert index["draft_classification_counts"] == dict(complete=18, scientific_target_missed=11,
                                                  verification_unresolved=3, incomplete=3)
prior_path = root / "bounded-plan-completion-audit.json"
prior = json.loads(prior_path.read_text())
for commitment in prior["commitments"][:-1]:
    for item in commitment["evidence"]:
        check(item)
failed_path = root / "plan-baseline-revalidation/support.json"
failed = json.loads(failed_path.read_text())
assert failed["status"] == "error" and failed["returncode"] == 1
assert "1 failed, 62 passed" in failed_path.with_suffix(".log").read_text()
budgets = [suite["result"]["resource_budget"] for suite in run["suites"]]
new_seconds = sum(budget["seconds"] for budget in budgets) + failed["resource_budget"]["seconds"]
documents = ["optimization-implementation-plan.md", "optimization-completion-gates.md",
             "optimization-capabilities.md", "optimization-continuation.md"]
result = dict(
    status="passed", producer=ref(__file__), parents=[ref(prior_path), ref(run_path), ref(native_path),
                                                     ref(index_path), ref(failed_path)],
    test_passes=counts, total_test_passes=sum(counts.values()),
    native_sources_verified=len(sources), native_archive=ref(native["provenance"]["source_snapshot"]),
    changed_preexisting_modules=changed, added_evidence_index_entries=added_evidence_entries,
    other_preexisting_module_bytes_unchanged=True, native_samples_identical_to_accepted_workaround=True,
    current_paper_linked_report_hashes_verified=len(references), case_count=35,
    original_matrix_classifications_unchanged=True, remaining_capabilities_explicit=True,
    historical_bounded_commitments=prior["commitments"],
    current_documents=[ref(Path("doc/design") / name) for name in documents]
        + [ref("doc/paper/veros-experiments.md"), ref("doc/paper/evidence-notes.md")],
    changed_test=ref("test/ad_baseline_test.py"),
    new_guarded_validation_seconds_including_failed_suite=new_seconds,
    maximum_sampled_process_tree_mib=max(budget["sampled_peak_process_tree_mib"] for budget in budgets),
    historical_guarded_worker_hours=80.04505479142594,
    resource_scope="New validation costs are separate from the historical campaign ledger. No matched workflow performance claim.",
    next_justified_experiment="Matched stratified zero-mixing rest and pressure-gradient check before passage refinement or optimization.",
    scope="The selected bounded commitments have verified results or recorded deferrals. The native workaround is scoped, noisy fitting was not performed, passage refinement fails, and global adjusted/chaotic capabilities remain unsupported. Historical document references retain their snapshot meaning.",
)
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: result[key] for key in ("status", "total_test_passes", "native_sources_verified",
    "current_paper_linked_report_hashes_verified", "new_guarded_validation_seconds_including_failed_suite")}))
