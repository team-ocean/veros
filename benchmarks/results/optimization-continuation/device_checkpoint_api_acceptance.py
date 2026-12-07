"""Bind public device checkpoint acceptance to native and independent evidence."""

import ast
import hashlib
import json
from pathlib import Path
import zipfile


root = Path(__file__).resolve().parent
output = root / "device-checkpoint-api-acceptance.json"
assert not output.exists()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def verify(item):
    assert ref(item["path"])["sha256"] == item["sha256"]


paths = [
    root / "native-reverse-regression-original/result.json",
    root / "device-api-regression-artifacts/test_full_native_reverse_match0/native-reverse.json",
    root / "device-checkpoint-api-source-compatibility.json",
    root / "geometry-public-device-checkpoint-verification.json",
    root / "checkpoint-device-memory-verification.json",
    root / "device-api-regressions-guard.json",
    root / "device-api-regression-experiment.json",
]
negative, positive, compatibility, composition, storage, guard, experiment = [
    json.loads(path.read_text()) for path in paths
]
assert negative["status"] == "failed"
for report in (positive, compatibility, composition, storage):
    assert report["status"] == "passed"
    verify(report["producer"])
assert "status" not in guard and "stop_reason" not in guard
assert positive["provenance"]["versions"] == negative["provenance"]["versions"]
assert positive["provenance"]["native_extensions"] == negative["provenance"]["native_extensions"]
assert positive["config"]["xla_flags"] == negative["config"]["xla_flags"]
assert "--xla_backend_optimization_level=0" not in positive["config"]["xla_flags"]
assert positive["reverse_compiler_options"] == {"xla_backend_optimization_level": 0}
assert positive["checkpoint_statistics"]["ram_storage_platform"] == "gpu"
assert positive["differentiated_floating_carry_fields"] == 124
for old, new in zip(negative["samples"], positive["samples"], strict=True):
    assert (old["field"], old["index"]) == (new["field"], new["index"])
    assert old["independent_dense_transpose"] == new["independent_dense_transpose"]
    assert new["passed"]
assert not next(row for row in negative["samples"] if row["field"] == "dsalt")["passed"]
with zipfile.ZipFile(negative["provenance"]["source_snapshot"]) as archive:
    before = ast.parse(archive.read("benchmarks/ad_demos/native_reverse_regression.py"))
after = ast.parse(Path(positive["producer"]["path"]).read_text())


def oracle_loops(tree):
    run = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run")
    return [ast.dump(node) for node in run.body if isinstance(node, ast.For)]


assert oracle_loops(before) == oracle_loops(after)
for change in compatibility["changes"]:
    assert ref(change["path"])["sha256"] == change["after_sha256"]
assert composition["public_checkpoint_device_argument_verified"]
assert composition["control_gradient_bitwise_host"]
assert storage["all_2192_restored_fields_bitwise"]
logs = []
for name, count in (("support", 64), ("checkpoint", 24), ("native", 5)):
    path = root / f"device-api-{name}-regressions.log"
    assert f"{count} passed" in path.read_text()
    logs.append(dict(log=ref(path), passed=count))
test_path = Path("test/native_reverse_regression_test.py")
test_tree = ast.parse(test_path.read_text())
native_test = next(node for node in test_tree.body if isinstance(node, ast.FunctionDef)
                   and node.name == "test_full_native_reverse_matches_independent_mixing_columns")
assert "device" in ast.unparse(native_test)
result = dict(
    status="passed", producer=ref(__file__), parents=[ref(path) for path in paths],
    native_test_source=ref(test_path), tests=logs, total_targeted_test_passes=93,
    negative_samples=negative["samples"], positive_samples=positive["samples"],
    public_reverse_compiler_options=positive["reverse_compiler_options"],
    public_checkpoint_device_verified=True, default_RAM_location_changed=False,
    default_compilation_policy_changed=False, physical_equations_changed=False,
    unique_compiler_transformation_identified=False,
    resource_budget=guard["resource_budget"], new_ocean_steps=0, completed_case=False,
    scope="The optional public device checkpoint and reverse compilation APIs pass independent storage, native dense-column and complete thirty-day inverse-composition checks. The original negative control and unchanged oracle remain preserved. This is scoped numerical and storage acceptance, not annual inference, useful finite geometry-update validation or a completed matrix cell.",
)
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status=result["status"], targeted_test_passes=93)))
