"""Index finite geometry-reference evidence without accepting a matrix case."""

from pathlib import Path
import hashlib
import json

from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).parent
output = root / "geometry-reference-progress.json"
assert not output.exists()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    path = root / (name + ".json")
    return json.loads(path.read_text()), reference(path)


test_records, nodes = [], set()
for name in (
    "geometry-reference-measure-verification",
    "geometry-reference-initial-verification",
    "geometry-reference-spacing-corrected-verification",
    "geometry-control-transpose-verification",
):
    report, record = read(name)
    assert report["status"] == "passed" and report["pytest_exit_code"] == 0
    called = {phase["node"] for phase in report["phases"] if phase["when"] == "call" and phase["outcome"] == "passed"}
    assert called == set(report["collected"])
    for test in report["tests"].values():
        assert reference(Path(test["path"]))["sha256"] == test["sha256"]
    nodes.update(called)
    test_records.append(dict(evidence=record, passed_nodes=len(called)))

forward, forward_record = read("global-geometry-reference-staggered-initial")
control, control_record = read("global-geometry-control-transpose")
taylor, taylor_record = read("global-geometry-reference-taylor")
prepared, prepared_record = read("global-geometry-prepared-accuracy")
for report in (forward, control, taylor, prepared):
    assert report["status"] == "passed" and all(check["passed"] for check in report["checks"])
assert taylor["parent"] == control_record
assert taylor["new_derivative_products"] == 0
assert control["control_count"] == control["control_jvp_count"] == 1
assert not control["full_state_vjp_verified"]
assert prepared["metrics"]["prepared_steps"] == 12
assert prepared["metrics"]["prepared_time_seconds"] == 12 * 86400
stops = []
for record in control["resource_stops"]:
    path = Path(record["path"])
    assert reference(path)["sha256"] == record["sha256"]
    guard = json.loads(path.read_text())
    assert guard["status"] == "resource_stop"
    stops.append(dict(evidence=record, **guard))

result = dict(
    status="passed",
    producer=reference(Path(__file__)),
    tests=test_records,
    unique_passed_test_nodes=len(nodes),
    global_initialization=dict(evidence=forward_record, result=forward["reference_result"]),
    global_startup_control_products=dict(
        evidence=control_record,
        taylor_evidence=taylor_record,
        gradient=control["gradient"],
        gradient_method=control["gradient_method"],
        full_state_vjp_verified=False,
    ),
    global_prepared_local_products=dict(
        evidence=prepared_record,
        prepared_days=12,
        gradient=prepared["gradient"],
        original_checks_passed=len(prepared["checks"]),
    ),
    global_full_state_vjp_resource_stops=stops,
    reference_responses_implemented=["local", "trajectory"],
    reference_responses_unimplemented=["equilibrium", "seasonal", "statistics"],
    matrix_cases_cleared=0,
    declared_trajectory_reference_verified=False,
    next_gate="Complete the original local geometry fit, grid-error optimization, depth optimization and discrete "
    "realization checks. Verify the declared 30-day trajectory before its full fit. Adjusted/statistical "
    "reference responses need implementation and independent numerical validation.",
    scope="Verified component and scalar-control reference evidence, with original numerical gates. Global "
    "fine-state reverse differentiation remains memory limited. No complete geometry matrix case is accepted.",
    new_ocean_operator_calls=0,
)
write_result(output, result)
print(dict(status=result["status"], tests=len(nodes), matrix_cases_cleared=0))
