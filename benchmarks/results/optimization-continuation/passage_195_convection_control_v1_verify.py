"""Reconstruct the controlled centered difference and quantify what it removes."""

import json
from pathlib import Path
import time

import numpy as np

from passage_anisotropic_tangent_cpu_v1_verify import COMPONENTS, measure
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-195-convection-control-v1"


def main():
    began = time.monotonic()
    report_ref = ref(ROOT / PREFIX / "result.json")
    guard_ref = ref(ROOT / (PREFIX + "-guard.json"))
    report = json.loads(checked(report_ref).read_text())
    guard = json.loads(checked(guard_ref).read_text())
    spec = json.loads(checked(report["specification"]).read_text())
    evidence = json.loads(checked(spec["tangent_decision"]).read_text())
    assert report["status"] == "measured" and guard.get("status") not in ("resource_stop", "error")
    assert report["AD_calls"] == report["optimization_calls"] == 0
    assert not evidence["local_tangent_passes"]
    assert report["override"]["restored_AST_identical"]
    checked(report["override"]["variant"])
    base = report["depths"]["195"]
    assert base["baseline_endpoint_bitwise"] and base["baseline_west_history_bitwise"]
    assert base["overridden_interface_steps"] == 0
    cuts = evidence["sections_m"]
    radius = .1
    original = next(row for row in evidence["comparisons"] if row["radius_m"] == radius)
    original_fd = np.asarray(original["independently_summed_FD_sv_per_m"])
    tangent = np.asarray(evidence["tangent_sv_per_m"])
    conditioned = []
    steps = base["steps"]
    for depth in (194.9, 195.1):
        lane = report["depths"][str(depth)]
        assert lane["steps"] == spec["steps_per_grid"]
        assert lane["overridden_interface_steps"] > 0
        assert lane["maximum_CFL"] <= .5 and lane["maximum_inventory_relative_drift"] <= 1e-12
        values, _ = measure(lane, cuts, depth)
        np.testing.assert_allclose(values, [list(lane["sections"][str(c)].values()) for c in cuts], rtol=0, atol=1e-12)
        conditioned.append(values)
        steps += lane["steps"]
    assert steps == spec["budget"]["maximum_ordinary_steps"]
    controlled_fd = (conditioned[1] - conditioned[0]) / (2 * radius)
    original_error = original_fd - tangent
    controlled_error = controlled_fd - tangent
    tangent_spec = json.loads(checked(json.loads(checked(evidence["report"]).read_text())["specification"]).read_text())
    passed = np.isclose(controlled_fd, tangent, rtol=tangent_spec["FD_relative_tolerance"],
        atol=tangent_spec["FD_absolute_tolerance_sv_per_m"])
    rows = {}
    for j, cut in enumerate(map(str, cuts)):
        rows[cut] = {
            name: dict(native_error_sv_per_m=float(original_error[j, k]),
                conditioned_error_sv_per_m=float(controlled_error[j, k]), passes=bool(passed[j, k]))
            for k, name in enumerate(COMPONENTS)}
    east_original = np.linalg.norm(original_error[-1, [0, 1, 3]])
    east_controlled = np.linalg.norm(controlled_error[-1, [0, 1, 3]])
    result = dict(status="verified_scoped_convection_switch_attribution", section_results=rows,
        controlled_radius_m=radius, all_conditional_comparisons_pass=bool(passed.all()),
        east_directional_error_norm_reduction_fraction=float(1 - east_controlled / east_original),
        original_local_derivative_gate_passes=False, original_coupled_gate_passes=False,
        ordinary_steps=steps, AD_calls=0, optimization_calls=0, report=report_ref, resource_guard=guard_ref,
        producer=ref(__file__), guarded_seconds=guard["resource_budget"]["seconds"], host_seconds=time.monotonic() - began)
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
