"""Verify the storage-conditioned transports using section net flow as an oracle."""

import json
from pathlib import Path
import time

import numpy as np

from passage_transport_attribution_v1 import LD, ROOT, arrays, digest, load
from passage_transport_history_saved_v1 import metrics, verify_analysis
from passage_transport_storage_v1 import PREFIX


def main(output):
    started = time.monotonic()
    names = [f"{PREFIX}-{suffix}.json" for suffix in ("specification", "decision", "guard")]
    spec, raw, guard = [json.loads((ROOT / name).read_text()) for name in names]
    assert not guard.get("returncode") and not guard.get("stop_reason")
    assert raw["specification_sha256"] == digest(ROOT / names[0])
    assert raw["producer_sha256"] == spec["producer_sha256"] == digest(ROOT / "passage_transport_storage_v1.py")
    history = load(spec["history"])
    case = load(dict(path="passage-transport-history-v1-specification.json", sha256=history["specification_sha256"]))
    endpoint = load(case["endpoint"])
    previous = load(dict(path="passage-transport-attribution-v1-specification.json", sha256=endpoint["specification_sha256"]))
    momentum = load(previous["momentum_decision"])
    native = load(load(momentum["full_window_budget"])["parent"])
    count, dt = case["steps"], LD(case["dt_seconds"])
    coarse, fine = native["runs"]
    face = 6 * coarse["horizontal_refinement"] + 1
    with arrays(coarse["endpoint"]) as data:
        area = data["dyt"][2:-2, None].astype(LD) * data["dzt"].astype(LD) * data["hfacU"][face, 2:-2]
    with arrays(coarse["work_velocity_archive"]) as data:
        coarse_flux = [data[f"u-{i:03d}"][face, 2:-2].astype(LD) * area / 1e6 for i in range(count)]
    with arrays(momentum["fields"][2]) as data:
        normal_terms = data["AB-normal-footprint"]
        remainder = data["AB-common-footprint-remainder"]
    share = area / area.sum()
    column_area = area.sum(axis=-1, keepdims=True)
    column_share = area / np.where(column_area > 0, column_area, 1)

    def remove_column_net(flux):
        return flux - flux.sum(axis=-1, keepdims=True) * column_share

    target = np.asarray(history["fine_transport_sv"], dtype=LD)
    totals = {name: [] for name in raw["summaries"]}
    normal, common = np.zeros_like(area), np.zeros_like(area)
    for step, c in enumerate(coarse_flux):
        for component in range(len(normal_terms[step])):
            normal += normal_terms[step, component] * area * dt / 1e6
            common += remainder[step, component] * area * dt / 1e6
        e, w, _ = target[step]
        delta_net = e - w - c.sum()
        # The independent oracle derives the constraint from section fluxes instead of storage records.
        storage_c = coarse["samples"][step]["flow_sv"][4]
        storage_f = fine["samples"][step]["flow_sv"][4]
        np.testing.assert_allclose(delta_net, storage_c - storage_f, rtol=2e-10, atol=2e-12)
        adjusted = c + delta_net * share
        totals["storage_only"].append(metrics(adjusted))
        totals["same_field_shear_and_storage"].append(metrics(adjusted + remove_column_net(normal + common)))
        totals["normal_footprint_shear_and_storage"].append(metrics(adjusted + remove_column_net(normal)))
    threshold = case["comparison_fraction"]
    outcomes = {}
    for label, series in totals.items():
        series = np.asarray(series)
        np.testing.assert_allclose(series, raw["transport_sv"][label], rtol=2e-10, atol=2e-12)
        summary = raw["summaries"][label]
        defined, passed = verify_analysis(series, target, summary, threshold, case["block_steps"])
        terminal = abs(series[-1] - target[-1]) / target[-1]
        np.testing.assert_allclose(terminal, summary["endpoint_relative_errors"], rtol=2e-10, atol=2e-12)
        blocks_passed = sum(max(block["integrated_relative_errors"]) <= threshold for block in summary["blocks"])
        outcomes[label] = dict(defined_steps=len(defined), simultaneous_passing_steps=len(passed),
                               hourly_comparisons_passed=blocks_passed, endpoint_passes=bool(max(terminal) <= threshold))
    result = dict(status="independently_verified_storage_conditioned_transport", clocks_verified=count,
                  outcomes=outcomes, new_ocean_steps=0, new_ocean_products=0,
                  primary_guarded_seconds=guard["resource_budget"]["seconds"], seconds=time.monotonic() - started,
                  sources={name: digest(ROOT / name) for name in names}, verifier_sha256=digest(Path(__file__)))
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-verification.json")
