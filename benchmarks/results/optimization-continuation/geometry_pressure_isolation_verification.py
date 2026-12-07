"""Bind pressure isolation results without accepting the failed geometry case."""

from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
output = root / "geometry-pressure-isolation-verification.json"
assert not output.exists()
names = ("geometry-pressure-operator-conditioning", "geometry-pressure-operator-conditioning-guard",
         "geometry-pressure-coefficient-tests", "geometry-pressure-coefficient-tests-guard",
         "geometry-pressure-coefficient-eager-tests", "geometry-pressure-coefficient-eager-tests-guard",
         "geometry-pressure-coefficient-eager-remaining-tests", "geometry-pressure-coefficient-eager-remaining-tests-guard",
         "geometry-pressure-coefficient-compiled-tests", "geometry-pressure-coefficient-compiled-tests-guard")
reports = {name: json.loads((root / (name + ".json")).read_text()) for name in names}
conditioning = reports[names[0]]
assert conditioning["status"] == "measured" and conditioning["coordinates"] == 4136
assert conditioning["direct_primal_relative_residual"] < 1e-12
assert conditioning["direct_transpose_relative_residual"] < 1e-12
for reference in (conditioning["producer"], conditioning["parent"], conditioning["frame"]):
    with Path(reference["path"]).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == reference["sha256"]
test_path = Path("test/scipy_jax_residual_test.py")
test_digest = hashlib.sha256(test_path.read_bytes()).hexdigest()
nodes = {"test/scipy_jax_residual_test.py::test_geometry_coefficients_and_boundary_pullback[" + value + "]"
         for value in ("1.0", "100000000.0", "1e-100")}
compiled = reports["geometry-pressure-coefficient-compiled-tests"]
assert compiled["status"] == "passed" and compiled["exit_code"] == 0
assert set(compiled["tests"]) == nodes
assert all(row["call"]["outcome"] == "passed" for row in compiled["tests"].values())
eager_passes = set()
for name in ("geometry-pressure-coefficient-eager-tests", "geometry-pressure-coefficient-eager-remaining-tests",
             "geometry-pressure-coefficient-compiled-tests"):
    report = reports[name]
    assert report["test_sources"][str(test_path)] == test_digest
    for reference in (report["runner"], report["test_source_snapshot"]):
        assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
    for path, digest in report["provenance"]["source_sha256"].items():
        if not path.endswith("/triage.py"):
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    if "eager" in name:
        eager_passes.update(node for node, row in report["tests"].items() if row.get("call", {}).get("outcome") == "passed")
assert eager_passes == nodes
for name, reason in (("geometry-pressure-coefficient-tests-guard", "available_memory_reserve"),
                     ("geometry-pressure-coefficient-eager-tests-guard", "process_memory_limit")):
    report = reports[name]
    assert report["status"] == "resource_stop"
    assert report["stop_reason"] == reason
for name in ("geometry-pressure-operator-conditioning-guard", "geometry-pressure-coefficient-eager-remaining-tests-guard",
             "geometry-pressure-coefficient-compiled-tests-guard"):
    assert "stop_reason" not in reports[name]
report = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(root / (name + ".json")), sha256=hashlib.sha256((root / (name + ".json")).read_bytes()).hexdigest())
             for name in names],
    compiled_passes=len(nodes), staged_eager_passes=len(eager_passes), preserved_resource_stops=2,
    test_source=dict(path=str(test_path), sha256=test_digest),
    estimated_pressure_condition_lower_bound=conditioning["estimated_one_norm_condition_lower_bound"],
    new_ocean_steps=0, completed_case=False,
    scope="Source-bound isolated pressure checks only. Preserve partial reports with terminal resource guards; "
          "combine eager passes at identical test source and verify all compiled checks complete. The saved-geometry "
          "LU estimate and four-coordinate coefficient/boundary regressions do not validate the native GPU pressure "
          "call, its actual timestep RHS, or the unresolved geometry trajectory transpose.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print("Verified three compiled and three staged eager pressure coefficient checks; original failure unchanged.")
