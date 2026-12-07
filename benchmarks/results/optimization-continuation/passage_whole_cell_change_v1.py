"""Measure the finite-change sensitivity to the independently aligned realization."""

import json
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref
from passage_whole_cell_cpu_v1_verify import DIRECTIONAL, measure

ROOT = Path(__file__).resolve().parent


def main():
    began = time.monotonic()
    evidence_ref = ref(ROOT / "passage-whole-cell-cpu-v1-decision.json")
    evidence = json.loads(checked(evidence_ref).read_text())
    report = json.loads(checked(evidence["report"]).read_text())
    spec = json.loads(checked(report["specification"]).read_text())
    baseline = json.loads(checked(spec["baseline_report"]).read_text())["along"]
    archived = json.loads(checked(spec["finite_report"]).read_text())
    depth = spec["depth_m"]
    partial = archived["depths"][str(depth)]["along"]
    whole = report["whole"]
    assert evidence["section_passes"] and depth == 155
    cuts = spec["cuts_m"]
    a, ha = measure(whole, np.asarray(spec["layer_thickness_m"]), depth, cuts, spec["storage_relative_tolerance"])
    b, hb = measure(partial, np.full(32, 25), depth, cuts, spec["storage_relative_tolerance"])
    zero, _ = measure(baseline, np.full(32, 25), 175, cuts, spec["storage_relative_tolerance"])
    np.testing.assert_array_equal(ha, hb)
    weights = 5000 * ha / 1e6
    section_rows = {}
    keep = [0, 1, 3]
    for cut in map(str, cuts):
        before = np.asarray(zero[cut]["flow"])[keep]
        native = np.asarray(b[cut]["flow"])[keep] - before
        independent = np.asarray(a[cut]["flow"])[keep] - before
        assert np.all(native < 0) and np.all(independent < 0)
        error = abs(independent - native) / abs(native)
        u_whole = a[cut]["occupied_layer_velocity"]
        u_partial = b[cut]["occupied_layer_velocity"]
        same = np.sign(u_partial) == np.sign(u_whole)
        changes = {}
        for direction, sign in (("eastward", 1), ("westward", -1)):
            terms = (np.maximum(sign * u_whole, 0) - np.maximum(sign * u_partial, 0)) * weights
            by_bottom = [float(terms[:, 0].sum()), float(terms[:, 1:].sum())]
            by_sign = [float(terms[same].sum()), float(terms[~same].sum())]
            column = DIRECTIONAL.index(direction)
            np.testing.assert_allclose([sum(by_bottom), sum(by_sign)], independent[column] - native[column], rtol=0, atol=1e-14)
            changes[direction] = dict(bottom_cell_sv=by_bottom[0], overlying_cells_sv=by_bottom[1],
                unchanged_velocity_sign_sv=by_sign[0], changed_velocity_sign_sv=by_sign[1])
        section_rows[cut] = dict(relative_errors=dict(zip(DIRECTIONAL, error, strict=True)),
            partial_change_sv=dict(zip(DIRECTIONAL, native, strict=True)),
            whole_change_sv=dict(zip(DIRECTIONAL, independent, strict=True)),
            bottom_velocity_direction_switches=int((~same[:, 0]).sum()),
            nonbottom_velocity_direction_switches=int((~same[:, 1:]).sum()), directional_difference_budgets=changes)
    west = str(cuts[0])
    source_difference = np.asarray(whole["west_flow_sv"]) - np.asarray(partial["west_flow_sv"])
    significant_west = np.flatnonzero(np.max(np.abs(source_difference[:, [0, 1, 3]]), axis=1) > 1e-12)
    assert significant_west[0] == 1
    assert np.max(np.abs(source_difference[0])) <= 1e-12
    floor = spec["comparison_fraction"]
    result = dict(status="verified_saved_whole_cell_change_comparison",
        comparison="Apply the previously used 10 percent finite-change scale to the two aperture realizations at the established 175-to-155 m depth change.",
        all_changes_within_scale=all(error <= floor for row in section_rows.values() for error in row["relative_errors"].values()),
        section_rows=section_rows, first_step_west_difference_sv=source_difference[0].tolist(),
        first_resolved_west_difference_step=int(significant_west[0] + 1),
        west_paired_endpoint_relative_error=evidence["endpoint_relative_errors"][west]["paired"],
        ordinary_steps=0, AD_calls=0, optimization_calls=0, evidence=evidence_ref, producer=ref(__file__),
        host_seconds=time.monotonic() - began)
    with (ROOT / "passage-whole-cell-change-v1-decision.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
