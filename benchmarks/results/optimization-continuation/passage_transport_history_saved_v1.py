"""Rebuild the time-resolved transport series in flux coordinates."""

import json
import math
from pathlib import Path
import time

import numpy as np

from passage_transport_attribution_v1 import LD, ROOT, arrays, digest, load
from passage_transport_history_v1 import PREFIX


def metrics(flux):
    gross = abs(flux).sum()
    net = flux.sum()
    return np.array([gross + net, gross - net, gross - abs(net)], dtype=LD) / 2


def verify_analysis(series, reference, report, threshold, block_length):
    defined, passed = [], []
    for pos, (entry, target) in enumerate(zip(series, reference, strict=True), start=1):
        if all(target > 0):
            defined.append(pos)
            if all(abs(a - b) <= threshold * b for a, b in zip(entry, target, strict=True)):
                passed.append(pos)
    assert len(defined) == report["defined_steps"] and len(passed) == report["simultaneous_pass_steps"]
    assert (passed[0] if passed else None) == report["early_first_pass_step"]
    failed = sorted(set(range(1, len(series) + 1)) - set(passed))
    assert (len(series) - failed[-1] if failed else len(series)) == report["consecutive_passing_steps_at_end"]

    def integral(a, b):
        return [abs(math.fsum(x) / math.fsum(y) - 1) for x, y in zip(a.T, b.T, strict=True)]

    np.testing.assert_allclose(integral(series, reference), report["full_window_integrated_relative_errors"], atol=2e-12, rtol=2e-10)
    norms = [math.hypot(*(x - y)) / math.hypot(*y) for x, y in zip(series.T, reference.T, strict=True)]
    np.testing.assert_allclose(norms, report["relative_RMS_errors"], atol=2e-12, rtol=2e-10)
    for index, row in enumerate(report["blocks"]):
        start, stop = index * block_length, (index + 1) * block_length
        assert row["first_step"] == start + 1 and row["last_step"] == stop
        assert row["defined_steps"] == sum(start < i <= stop for i in defined)
        assert row["simultaneous_pass_steps"] == sum(start < i <= stop for i in passed)
        np.testing.assert_allclose(integral(series[start:stop], reference[start:stop]),
                                   row["integrated_relative_errors"], atol=2e-12, rtol=2e-10)
    return defined, passed


def main(output):
    started = time.monotonic()
    names = [f"{PREFIX}-{suffix}.json" for suffix in ("specification", "decision", "guard")]
    spec, raw, guard = [json.loads((ROOT / name).read_text()) for name in names]
    assert not guard.get("returncode") and not guard.get("stop_reason")
    assert raw["specification_sha256"] == digest(ROOT / names[0])
    assert raw["producer_sha256"] == spec["producer_sha256"] == digest(ROOT / "passage_transport_history_v1.py")
    assert raw["status"] == "measured_saved_passage_transport_history" and raw["verified_endpoint"]
    endpoint = load(spec["endpoint"])
    earlier = load(dict(path="passage-transport-attribution-v1-specification.json", sha256=endpoint["specification_sha256"]))
    decision = load(earlier["momentum_decision"])
    native = load(load(decision["full_window_budget"])["parent"])
    count, dt = spec["steps"], LD(spec["dt_seconds"])
    assert raw["times_seconds"] == [int(dt) * i for i in range(1, count + 1)]
    assert raw["native_velocity_samples"] == 2 * count
    native_flows = []
    areas = []
    for row in native["runs"]:
        h = row["horizontal_refinement"]
        face = 6 * h + 1
        with arrays(row["endpoint"]) as saved:
            area = saved["dyt"][2:-2, None].astype(LD) * saved["dzt"].astype(LD) * saved["hfacU"][face, 2:-2]
        with arrays(row["work_velocity_archive"]) as archive:
            native_flows.append(np.asarray([area * archive[f"u-{index:03d}"][face, 2:-2].astype(LD) / 1e6 for index in range(count)]))
        areas.append(area)
    coarse, fine = native_flows
    area = areas[0]
    mapped = fine.reshape(count, area.shape[0], 2, area.shape[1]).sum(axis=2)
    per_column = area.sum(axis=-1, keepdims=True)
    wet_share = area / np.where(per_column > 0, per_column, 1)

    def mean(flux):
        return flux.sum(axis=-1, keepdims=True) * wet_share

    with arrays(decision["fields"][2]) as footprint:
        normal_terms = footprint["AB-normal-footprint"]
        common_terms = footprint["AB-common-footprint-remainder"]
    series = {label: [] for label in raw["summary"]}
    target = []
    normal = np.zeros_like(area)
    common = np.zeros_like(area)
    for i, (c, f, mapped_flux) in enumerate(zip(coarse, fine, mapped, strict=True)):
        for component in range(normal_terms.shape[1]):
            normal += normal_terms[i, component] * area * dt / 1e6
            common += common_terms[i, component] * area * dt / 1e6
        normal_shear = normal - mean(normal)
        same = normal_shear + common - mean(common)
        expected_mean = mean(mapped_flux - c)
        for label, flux in (("coarse", c), ("normal_footprint_shear", c + normal_shear),
                            ("same_field_shear", c + same), ("depth_mean", c + expected_mean),
                            ("same_field_shear_and_depth_mean", c + same + expected_mean),
                            ("complete_mapped_difference", mapped_flux)):
            series[label].append(metrics(flux))
        target.append(metrics(f))
    reference = np.asarray(target)
    np.testing.assert_allclose(reference, raw["fine_transport_sv"], atol=2e-12, rtol=2e-10)
    outcomes = {}
    for label, values in series.items():
        values = np.asarray(values)
        np.testing.assert_allclose(values, raw["transport_sv"][label], atol=2e-12, rtol=2e-10)
        outcomes[label] = verify_analysis(values, reference, raw["summary"][label], spec["comparison_fraction"], spec["block_steps"])
    label = "same_field_shear_and_depth_mean"
    defined, passed = outcomes[label]
    examples = []
    for step in sorted(set(defined) - set(passed)):
        ref = reference[step - 1]
        values = np.asarray(series[label][step - 1])
        error = abs(values - ref)
        examples.append(dict(step=step, seconds=step * int(dt), relative_errors=(error / ref).astype(float).tolist(),
                             absolute_errors_sv=error.astype(float).tolist(), fine_transport_sv=ref.astype(float).tolist()))
    result = dict(status="independently_verified_passage_transport_history", levels=area.shape[-1],
                  clocks_verified=count, output_series_verified=len(series) + 1, defined_steps=len(defined),
                  combined_passing_steps=len(passed), combined_misses=examples, new_ocean_steps=0, new_ocean_products=0,
                  primary_guarded_seconds=guard["resource_budget"]["seconds"], seconds=time.monotonic() - started,
                  sources={name: digest(ROOT / name) for name in names}, verifier_sha256=digest(Path(__file__)))
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-verification.json")
