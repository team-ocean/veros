"""Verify the section flux attribution by quadrature at exact sign intervals."""

import json
from pathlib import Path
import time

import numpy as np

from passage_transport_attribution_v1 import LD, PREFIX, ROOT, arrays, digest, load


def main(output):
    started = time.monotonic()
    names = [f"{PREFIX}-{suffix}.json" for suffix in ("specification", "decision", "guard")]
    spec, raw, guard = [json.loads((ROOT / name).read_text()) for name in names]
    assert not guard.get("returncode") and not guard.get("stop_reason")
    assert raw["specification_sha256"] == digest(ROOT / names[0])
    assert raw["producer_sha256"] == spec["producer_sha256"] == digest(ROOT / "passage_transport_attribution_v1.py")
    decision = load(spec["momentum_decision"])
    native = load(load(decision["full_window_budget"])["parent"])
    velocity_fluxes = {}
    for row in native["runs"]:
        h = row["horizontal_refinement"]
        face = 6 * h + 1
        for endpoint in ("initial", "endpoint"):
            with arrays(row[endpoint]) as saved:
                area = saved["dyt"][2:-2, None].astype(LD) * saved["dzt"].astype(LD) * saved["hfacU"][face, 2:-2]
                u = saved["u"][face, 2:-2, :, int(saved["tau"])].astype(LD)
                velocity_fluxes[h, endpoint] = area * u / 1e6

    with arrays(decision["fields"][0]) as full, arrays(decision["fields"][1]) as operator, arrays(decision["fields"][2]) as footprint:
        area = full["h2-area"]
        coarse = velocity_fluxes[2, "endpoint"]
        fine = velocity_fluxes[4, "endpoint"]
        restrict = lambda value: value.reshape(area.shape[0], 2, area.shape[1]).sum(axis=1)
        delta = restrict(fine) - coarse
        init_delta = restrict(velocity_fluxes[4, "initial"]) - velocity_fluxes[2, "initial"]
        total_area = area.sum(axis=1, keepdims=True)
        volume_share = area / np.where(total_area > 0, total_area, 1)

        def anomaly(flux):
            return flux - flux.sum(axis=1, keepdims=True) * volume_share

        directions = ("zonal", "meridional", "vertical")

        def integrated_flux(data, prefix):
            return anomaly(sum(data[f"{prefix}-cumulative-{d}"] for d in directions) * area / 1e6)

        parts = dict(initial_shear=anomaly(init_delta), depth_mean=delta.sum(axis=1, keepdims=True) * volume_share,
                     normal_footprint=integrated_flux(footprint, "normal_footprint"),
                     common_footprint_remainder=integrated_flux(footprint, "common_footprint_remainder"),
                     mapped_state=integrated_flux(operator, "mapped_state"),
                     hydrostatic=full["delta-cumulative-hydrostatic"] * area / 1e6,
                     mixing=full["delta-cumulative-mixing"] * area / 1e6)
        np.testing.assert_allclose(sum(parts.values()), delta, rtol=2e-10, atol=2e-12)

    interface_changes = -coarse[delta != 0] / delta[delta != 0]
    net_change = delta.sum()
    net_flip = -coarse.sum() / net_change if net_change else LD(0)
    boundaries = np.unique(np.concatenate(([LD(0), LD(1)], interface_changes[(0 < interface_changes) & (interface_changes < 1)],
                                           [net_flip] if 0 < net_flip < 1 else [])))
    totals = {name: np.zeros(3, dtype=LD) for name in parts}
    for lo, hi in zip(boundaries[:-1], boundaries[1:], strict=True):
        flux = coarse + ((lo + hi) / 2) * delta
        for name, part in parts.items():
            east = part[flux > 0].sum()
            west = -part[flux < 0].sum()
            totals[name] += (hi - lo) * np.asarray([east, west, west if flux.sum() >= 0 else east], dtype=LD)
    for name, contribution in totals.items():
        np.testing.assert_allclose(contribution, raw["contributions_sv"][name], rtol=2e-10, atol=2e-12)

    def measures(flux):
        gross, net = abs(flux).sum(), flux.sum()
        return np.array([gross + net, gross - net, gross - abs(net)], dtype=LD) / 2

    target = measures(fine)
    np.testing.assert_allclose(target, raw["fine_transport_sv"], rtol=2e-10, atol=2e-12)
    np.testing.assert_allclose(target - measures(restrict(fine)), raw["contributions_sv"]["fine_sign_cancellation_in_restriction"], atol=2e-12)
    same = parts["normal_footprint"] + parts["common_footprint_remainder"]
    mean = parts["depth_mean"]
    threshold = load(spec["density_verification"])["spatial_threshold"]
    for name, correction in (("same_field_shear", same), ("depth_mean", mean),
                             ("same_field_shear_and_depth_mean", same + mean), ("complete_mapped_difference", delta)):
        errors = abs(measures(coarse + correction) - target) / target
        trial = raw["diagnostic_replacements"][name]
        np.testing.assert_allclose(errors, trial["relative_errors"], rtol=2e-10, atol=2e-12)
        assert bool(np.all(errors <= threshold)) == trial["descriptive_ten_percent_screen"]
    result = dict(status="independently_verified_transport_attribution", integration_intervals=len(boundaries) - 1,
                  comparisons_verified=4, new_ocean_steps=0, new_ocean_products=0,
                  primary_guarded_seconds=guard["resource_budget"]["seconds"], seconds=time.monotonic() - started,
                  sources={name: digest(ROOT / name) for name in names}, verifier_sha256=digest(Path(__file__)))
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-verification.json")
