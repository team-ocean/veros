"""Translate the saved fixed-density momentum discrepancy into section transports."""

import json
from pathlib import Path
import time

import numpy as np

from published_geometry_support_reconciliation_v1 import ROOT, digest, verified


PREFIX = "passage-transport-attribution-v1"
LD = np.longdouble


def load(item):
    return json.loads(verified(item["path"], item["sha256"]).read_text())


def arrays(item):
    return np.load(verified(item["path"], item["sha256"]), allow_pickle=False)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-12)


def transport(velocity, area):
    flow = velocity * area / 1e6
    east, west = np.maximum(flow, 0).sum(), np.maximum(-flow, 0).sum()
    return np.array([east, west, min(east, west)], dtype=LD)


def positive_fraction(start, end):
    change = end - start
    return np.divide(np.maximum(end, 0) - np.maximum(start, 0), change,
                     out=np.array(start > 0, dtype=LD), where=change != 0)


def main():
    started = time.monotonic()
    spec_path = ROOT / f"{PREFIX}-specification.json"
    spec = json.loads(spec_path.read_text())
    assert spec["producer_sha256"] == digest(Path(__file__))
    decision, validation = (load(spec[name]) for name in ("momentum_decision", "density_verification"))
    assert validation["status"] == "verified" and not validation["spatial_screen_passed"]
    momentum = load(decision["full_window_budget"])
    parent = load(momentum["parent"])
    assert momentum["fields"] == decision["fields"][0]
    assert parent["status"] == "measured" and not parent["original_coupled_transport_gate_passes"]
    assert [row["horizontal_refinement"] for row in parent["runs"]] == [2, 4]
    velocities, areas, initials = [], [], []
    for row in parent["runs"]:
        face = 6 * row["horizontal_refinement"] + 1
        for name, sink in (("initial", initials), ("endpoint", velocities)):
            with arrays(row[name]) as data:
                sink.append(data["u"][face, 2:-2, :, int(data["tau"])].astype(LD))
                if name == "endpoint":
                    areas.append(data["dyt"][2:-2, None].astype(LD) * data["dzt"].astype(LD) * data["hfacU"][face, 2:-2])
    coarse, fine = velocities
    area, fine_area = areas
    weights = fine_area.reshape(area.shape[0], 2, area.shape[1])
    np.testing.assert_array_equal(weights.sum(axis=1), area)
    wet = area > 0

    def restrict(value):
        return (value.reshape(weights.shape) * weights).sum(axis=1) / np.where(wet, area, 1)

    def depth_mean(value):
        column_area = area.sum(axis=-1, keepdims=True)
        return (value * area).sum(axis=-1, keepdims=True) / np.where(column_area > 0, column_area, 1) * wet

    def shear(value):
        return value * wet - depth_mean(value)

    reference = transport(fine, fine_area)
    initial = transport(coarse, area)
    fine_mapped = restrict(fine)
    mapped_transport = transport(fine_mapped, area)
    for computed, row in zip((initial, reference), validation["runs"], strict=True):
        close(computed, np.array(row["endpoint_flow_sv"])[[0, 1, 3]])
    denom = abs(reference)
    close(abs(reference - initial) / denom, validation["spatial_relative_errors"])

    delta = (fine_mapped - coarse) * wet
    directions = ("zonal", "meridional", "vertical")
    with arrays(decision["fields"][0]) as full, arrays(decision["fields"][1]) as operator, arrays(decision["fields"][2]) as footprint:
        for data, key in ((full, "h2-area"), (operator, "area"), (footprint, "area")):
            np.testing.assert_array_equal(data[key], area)
        mean = depth_mean(delta)
        initial_shear = shear(restrict(initials[1]) - initials[0])
        normal = shear(sum(footprint[f"normal_footprint-cumulative-{name}"] for name in directions))
        remainder = shear(sum(footprint[f"common_footprint_remainder-cumulative-{name}"] for name in directions))
        same_field = shear(sum(operator[f"same_field_operator-cumulative-{name}"] for name in directions))
        close(normal + remainder, same_field)
        components = dict(initial_shear=initial_shear, depth_mean=mean, normal_footprint=normal,
                          common_footprint_remainder=remainder,
                          mapped_state=shear(sum(operator[f"mapped_state-cumulative-{name}"] for name in directions)),
                          hydrostatic=full["delta-cumulative-hydrostatic"], mixing=full["delta-cumulative-mixing"])
        close(sum(components.values()), delta)
        close(shear(delta) - initial_shear, full["delta-observed-shear"])

    fraction = positive_fraction(coarse, fine_mapped)
    initial_net = initial[0] - initial[1]
    mapped_net = mapped_transport[0] - mapped_transport[1]
    net_sign = 2 * positive_fraction(initial_net, mapped_net) - 1
    pieces = {}
    for name, velocity in components.items():
        flux = velocity * area / 1e6
        east, west = np.sum(fraction * flux), np.sum((fraction - 1) * flux)
        pieces[name] = np.array([east, west, (east + west - net_sign * flux.sum()) / 2], dtype=LD)
    pieces["fine_sign_cancellation_in_restriction"] = reference - mapped_transport
    close(sum(pieces.values()), reference - initial)

    trials = {}
    for name, correction in (("same_field_shear", same_field), ("depth_mean", mean),
                             ("same_field_shear_and_depth_mean", same_field + mean),
                             ("complete_mapped_difference", delta)):
        flow = transport(coarse + correction, area)
        errors = abs(flow - reference) / denom
        trials[name] = dict(transport_sv=flow.astype(float).tolist(), relative_errors=errors.astype(float).tolist(),
                            descriptive_ten_percent_screen=bool(np.all(errors <= validation["spatial_threshold"])))
    measured = dict(
        status="verified_saved_transport_attribution", observables=["eastward", "westward", "paired"],
        coarse_transport_sv=initial.astype(float).tolist(), fine_transport_sv=reference.astype(float).tolist(),
        contributions_sv={k: v.astype(float).tolist() for k, v in pieces.items()},
        contribution_closure_error_sv=float(np.max(abs(sum(pieces.values()) - (reference - initial)))),
        diagnostic_replacements=trials, new_ocean_steps=0, new_ocean_products=0,
        scope=spec["scope"], seconds=time.monotonic() - started,
        specification_sha256=digest(spec_path), producer_sha256=spec["producer_sha256"],
    )
    with (ROOT / f"{PREFIX}-decision.json").open("x") as output:
        json.dump(measured, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
