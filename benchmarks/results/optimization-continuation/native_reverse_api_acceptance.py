"""Bind native API acceptance to its negative control, source scopes and tests."""

from pathlib import Path
import ast
import hashlib
import json
import zipfile

root = Path(__file__).resolve().parent
output = root / "native-reverse-api-acceptance.json"
assert not output.exists()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def verify(item):
    assert ref(item["path"])["sha256"] == item["sha256"]


negative_path = root / "native-reverse-regression-original/result.json"
positive_paths = list((root / "native-api-regression-artifacts").rglob("native-reverse.json"))
assert len(positive_paths) == 1
positive_path = positive_paths[0]
compatibility_path = root / "native-reverse-api-source-compatibility-v2.json"
composition_path = root / "geometry-device-checkpoint-verification.json"
guard_path = root / "native-api-regressions-guard.json"
negative, positive, compatibility, composition, guard = [json.loads(path.read_text()) for path in
    (negative_path, positive_path, compatibility_path, composition_path, guard_path)]
assert negative["status"] == "failed" and positive["status"] == "passed"
assert compatibility["status"] == composition["status"] == "passed"
assert "status" not in guard and "stop_reason" not in guard
verify(positive["producer"])
verify(compatibility["producer"])
verify(composition["producer"])
assert negative["provenance"]["versions"] == positive["provenance"]["versions"]
assert negative["provenance"]["native_extensions"] == positive["provenance"]["native_extensions"]
assert negative["config"]["xla_flags"] == positive["config"]["xla_flags"]
assert "--xla_backend_optimization_level=0" not in positive["config"]["xla_flags"]
assert positive["reverse_compiler_options"] == {"xla_backend_optimization_level": 0}
assert positive["differentiated_floating_carry_fields"] == 124
for old, new in zip(negative["samples"], positive["samples"]):
    assert old["field"] == new["field"] and old["index"] == new["index"]
    assert old["independent_dense_transpose"] == new["independent_dense_transpose"]
    assert new["passed"]
assert not next(row for row in negative["samples"] if row["field"] == "dsalt")["passed"]
with zipfile.ZipFile(negative["provenance"]["source_snapshot"]) as archive:
    raw = archive.read("benchmarks/ad_demos/native_reverse_regression.py")
    assert hashlib.sha256(raw).hexdigest() == negative["producer"]["sha256"]
    before = next(node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef) and node.name == "run")
after = next(node for node in ast.parse(Path(positive["producer"]["path"]).read_text()).body if isinstance(node, ast.FunctionDef) and node.name == "run")
assert [ast.dump(node) for node in before.body if isinstance(node, ast.For)] == [ast.dump(node) for node in after.body if isinstance(node, ast.For)]
test_snapshot = root / "native-api-regression-test-source.py"
current_test = Path("test/native_reverse_regression_test.py")
def native_test(path):
    return next(node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == "test_full_native_reverse_matches_independent_mixing_columns")
assert ast.dump(native_test(test_snapshot)) == ast.dump(native_test(current_test))
logs = [("support", "64 passed", 64), ("checkpoint", "22 passed", 22), ("native", "1 passed", 1), ("cli-scope", "2 passed", 2)]
references = []
for name, expected, count in logs:
    path = root / ("native-api-" + name + "-regressions.log")
    assert expected in path.read_text(), name
    references.append(dict(log=ref(path), passed=count))
for item in compatibility["changes"]:
    assert ref(item["path"])["sha256"] == item["after_sha256"]
result = dict(status="passed", producer=ref(__file__),
              parents=[ref(path) for path in (negative_path, positive_path, compatibility_path, composition_path, guard_path)],
              test_source_snapshot=ref(test_snapshot), current_test_source=ref(current_test), tests=references,
              total_targeted_test_passes=89, negative_samples=negative["samples"], positive_samples=positive["samples"],
              public_reverse_compiler_options={"xla_backend_optimization_level": 0},
              reverse_only_workaround_implemented=True, default_compilation_policy_changed=False,
              physical_equations_changed=False, unique_compiler_transformation_identified=False,
              resource_budget=guard["resource_budget"], new_ocean_steps=0, completed_case=False,
              scope="The optional public reverse compilation API passes a new native regression whose unmodified negative control fails independently. Its numerical oracle and checks are unchanged. Source-compatible public API use and prototype GPU checkpoints also pass the complete saved thirty-day inverse composition. This establishes a scoped workaround, not a default-policy fix, a unique compiler diagnosis, useful finite geometry updates, or a completed matrix cell.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status=result["status"], targeted_test_passes=result["total_targeted_test_passes"])))
