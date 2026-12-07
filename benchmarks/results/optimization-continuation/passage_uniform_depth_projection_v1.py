"""Separate aperture transport lost in averaging from the native velocity difference."""

import json
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref
from passage_whole_cell_cpu_v1_verify import DIRECTIONAL, measure

ROOT = Path(__file__).resolve().parent


def directional(velocity, layers):
    u = velocity.astype(np.longdouble)
    rates = [np.sum(np.maximum(sign * u, 0) * layers) * 5000 / 1e6 for sign in (1, -1)]
    return np.asarray([*rates, min(rates)], dtype=np.longdouble)


def section_projection(whole, partial, fine_width, partial_width):
    origin = -fine_width.sum()
    a = origin + np.r_[0, np.cumsum(fine_width)]
    b = origin + np.r_[0, np.cumsum(partial_width)]
    weights = np.maximum(0, np.minimum(a[1:, None], b[None, 1:]) -
        np.maximum(a[:-1, None], b[None, :-1]))
    np.testing.assert_array_equal(weights.sum(axis=0), partial_width)
    np.testing.assert_array_equal(weights.sum(axis=1), fine_width)
    mapped = whole.astype(np.longdouble) @ weights / partial_width
    fine = directional(whole, fine_width)
    avg = directional(mapped, partial_width)
    original = directional(partial, partial_width)
    np.testing.assert_allclose(fine[0] - fine[1], avg[0] - avg[1], rtol=0, atol=1e-14)
    np.testing.assert_allclose((fine - avg)[:2], np.repeat(fine[2] - avg[2], 2), rtol=0, atol=1e-14)
    return dict(raw_error=(fine - original), change_by_rectifying_before_averaging=(fine - avg),
        native_velocity_error_after_projection=(avg - original))


def main():
    began = time.monotonic()
    evidence_ref = ref(ROOT / "passage-uniform-depth-changes-cpu-v1-decision.json")
    evidence = json.loads(checked(evidence_ref).read_text())
    assert evidence["section_passes"] and not evidence["finite_change_passes"]
    report = json.loads(checked(evidence["report"]).read_text())
    spec = json.loads(checked(report["specification"]).read_text())
    partial = json.loads(checked(spec["finite_report"]).read_text())["depths"]
    baseline = json.loads(checked(spec["baseline_report"]).read_text())["along"]
    verified_155 = json.loads(checked(spec["verified_uniform_155"]).read_text())
    old_155 = json.loads(checked(verified_155["report"]).read_text())["whole"]
    rows = {}
    cuts, layers, tolerance = spec["cuts_m"], np.asarray(spec["layer_thickness_m"]), spec["storage_relative_tolerance"]
    for depth in ("155", "175", "195"):
        source = old_155 if depth == "155" else report["depths"][depth]
        old = baseline if depth == "175" else partial[depth]["along"]
        fine, hu = measure(source, layers, int(depth), cuts, tolerance)
        coarse, hp = measure(old, np.full(32, 25), int(depth), cuts, tolerance)
        rows[depth] = {cut: section_projection(fine[cut]["occupied_layer_velocity"], coarse[cut]["occupied_layer_velocity"],
            hu, hp) for cut in fine}

    def labeled(values):
        return dict(zip(DIRECTIONAL, values.astype(float), strict=True))

    changes = {}
    for depth in ("155", "195"):
        changes[depth] = {}
        for cut in map(str, cuts):
            difference = {name: value - rows["175"][cut][name] for name, value in rows[depth][cut].items()}
            np.testing.assert_allclose(difference["raw_error"], difference["change_by_rectifying_before_averaging"] +
                difference["native_velocity_error_after_projection"], atol=1e-14, rtol=0)
            changes[depth][cut] = {name: labeled(array) for name, array in difference.items()}
    result = dict(status="verified_saved_vertical_averaging_partition", evidence=evidence_ref, producer=ref(__file__),
        endpoint_errors_sv={depth: {cut: {name: labeled(array) for name, array in row.items()}
            for cut, row in sections.items()} for depth, sections in rows.items()},
        finite_change_errors_sv=changes, ordinary_steps=0, AD_calls=0, optimization_calls=0,
        host_seconds=time.monotonic() - began)
    with (ROOT / "passage-uniform-depth-projection-v1-decision.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
