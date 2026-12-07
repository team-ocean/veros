"""Project a held-out-validated TKE jump into the archived geometry loss."""

from decimal import Decimal as D, localcontext
import json
from pathlib import Path
import time

from published_directional_ordinary_v1 import read, write
from published_geometry_anchor_v1 import ROOT, sha256


PREFIX = "published-inverse-switch-counterfactual-v1"


def bound(name, spec):
    item = spec[name]
    return read(item["path"], item["sha256"])


def main(output):
    started = time.monotonic()
    spec_name = f"{PREFIX}-specification.json"
    spec = read(spec_name)
    assert sha256(Path(__file__)) == spec["producer_sha256"]
    transfer, inverse, event, partition = [bound(name, spec) for name in ("transfer", "inverse", "event", "partition")]
    assert transfer["day20"]["passes"] and transfer["day30"]["passes"]
    assert inverse["status"] == "two_radius_derivative_excluded"
    assert partition["parent"]["sha256"] == spec["inverse"]["sha256"]
    ordinary_spec_name = "published-inverse-ordinary-v1-specification.json"
    ordinary_spec = read(ordinary_spec_name, inverse["sources"][ordinary_spec_name])
    ordinary_name = "published-inverse-ordinary-v1/result.json"
    ordinary = read(ordinary_name, inverse["sources"][ordinary_name])
    transfer_name = "published-inverse-switch-transfer-v1/native.json"
    native = read(transfer_name, transfer["sources"][transfer_name])
    assert ordinary["common_derivative_possible"] is False and native["day30_evaluated"]
    affected = spec["affected_path"]
    for label, saved in event["daily_closure"].items():
        assert (saved["17"]["tke"] > 0) == (label == affected)
        assert saved["18"]["above_floor"] == (label == affected)

    with localcontext() as ctx:
        ctx.prec = 48
        days = inverse["days"]
        assert days == [10, 20, 30]
        trajectories = {}
        for label, path in ordinary["paths"].items():
            assert [frame["day"] for frame in path["boundaries"]] == days
            trajectories[label] = tuple(D(value) for frame in path["boundaries"] for value in frame["reference_observations"])
        active = trajectories[affected]
        for day in (20, 30):
            offset = days.index(day)*32
            assert tuple(D(value) for value in native["lanes"]["baseline"][str(day)]) == active[offset:offset+32]

        def replay(label):
            return active[:32] + tuple(D(value) for day in (20, 30) for value in native["lanes"][label][str(day)])

        local = replay("du_slope")
        crossed = replay("jump_training")
        r_on, r_off = D(spec["du_slope_alpha"]), D(spec["du_jump_alpha"])
        jump = tuple(c - a - r_off / r_on * (p - a) for c, a, p in zip(crossed, active, local, strict=True))
        goal = trajectories["truth"]
        scales = tuple(max(abs(a - y), D("0.001")) for a, y in zip(trajectories["base"], goal, strict=True))
        size = len(scales)
        assert size == 96

        def loss(values):
            return sum(((x - y)/s)**2 for x, y, s in zip(values, goal, scales, strict=True)) / size

        corrected = tuple(a + j for a, j in zip(active, jump, strict=True))
        element_changes = tuple((2 * (a - y) * j + j*j) / (s*s*size)
                                for a, y, j, s in zip(active, goal, jump, scales, strict=True))
        difference = loss(corrected) - loss(active)
        assert abs(sum(element_changes) - difference) < D("1e-45")
        assert abs(difference - D(str(transfer["day30"]["training_jump"]))) < D("1e-9")
        rtol, atol = D(str(ordinary_spec["ordinary_rtol"])), D(str(ordinary_spec["ordinary_atol"]))

        def interval(center):
            assert center < -atol
            return (center - atol) / (1 - rtol), (center + atol) / (1 + rtol)

        observations = []
        for old in inverse["comparisons"]:
            radius = D(str(old["radius"]))
            plus_key, minus_key = format(float(radius), ".0e"), format(-float(radius), ".0e")
            plus, minus = trajectories[plus_key], trajectories[minus_key]
            native = (loss(plus) - loss(minus)) / (2 * radius)
            assert abs(native - D(str(old["oracle_difference"]))) < D("1e-10")
            alternative = native + (difference / (2 * radius) if plus_key == affected else 0)
            observations.append(dict(radius=float(radius), ordinary=float(native), branch_counterfactual=float(alternative),
                                     original_interval=[float(x) for x in interval(native)],
                                     counterfactual_interval=[float(x) for x in interval(alternative)]))
        original_gap = observations[0]["ordinary"] - observations[1]["ordinary"]
        remaining_gap = observations[0]["branch_counterfactual"] - observations[1]["branch_counterfactual"]
        original_low = max(row["original_interval"][0] for row in observations)
        original_high = min(row["original_interval"][1] for row in observations)
        low = max(row["counterfactual_interval"][0] for row in observations)
        high = min(row["counterfactual_interval"][1] for row in observations)
        assert original_low > original_high
        breakdown = {str(day): float(sum(element_changes[i*32:(i+1)*32])) for i, day in enumerate(days)}
        result = dict(
            status="verified_saved_geometry_loss_counterfactual", affected_path=affected, comparisons=observations,
            counterfactual_intervals_intersect=low <= high, counterfactual_intersection=[low, high],
            original_difference_gap=original_gap, counterfactual_difference_gap=remaining_gap,
            absolute_gap_reduction_fraction=1-abs(remaining_gap)/abs(original_gap),
            trained_loss_correction=float(difference), correction_by_day=breakdown,
            original_gate_changed=False, new_ocean_steps=0, new_ocean_products=0,
            specification_sha256=sha256(ROOT / spec_name), producer_sha256=sha256(Path(__file__)),
            scope=spec["scope"], seconds=time.monotonic()-started,
        )
    assert not output.exists()
    write(output, result)


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
