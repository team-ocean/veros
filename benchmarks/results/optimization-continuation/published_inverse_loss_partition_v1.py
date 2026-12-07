"""Separate observation response and nonlinear loss terms at the two saved radii."""

from decimal import Decimal as D
import json
from pathlib import Path

from published_directional_ordinary_v1 import read
from published_directional_v1 import ROOT, sha256


PARENT = "published-inverse-ordinary-v1-decision.json"
PARENT_SHA256 = "40125c5a92f16facbcb8cd5b57fd6de3ff299d19442ff98334f9ea871bd7af56"


def main(output):
    parent = read(PARENT, PARENT_SHA256)
    assert parent["status"] == "two_radius_derivative_excluded"
    raw_name = "published-inverse-ordinary-v1/result.json"
    raw = read(raw_name, parent["sources"][raw_name])
    assert raw["native_steps"] == 180
    paths = raw["paths"]
    observations = {
        label: [D(value) for item in path["boundaries"] for value in item["reference_observations"]]
        for label, path in paths.items()
    }
    base, truth = observations["base"], observations["truth"]
    residual = [b - t for b, t in zip(base, truth, strict=True)]
    weights = [max(abs(value), D("0.001")) for value in residual]
    count = len(base)
    assert count == len(parent["days"]) * 32
    results = []
    for row in parent["comparisons"]:
        radius = row["radius"]
        plus, minus = observations[format(radius, ".0e")], observations[format(-radius, ".0e")]
        linear, quadratic, direct, odd_products = [], [], [], []
        for p, m, b, t, error, weight in zip(plus, minus, base, truth, residual, weights, strict=True):
            odd = (p - m) / (2 * D(str(radius)))
            even = (p + m) / 2 - b
            scale = count * weight**2
            linear.append(2 * odd * error / scale)
            quadratic.append(2 * odd * even / scale)
            direct.append(((p - t)**2 - (m - t)**2) / (2 * D(str(radius)) * scale))
            odd_products.append(odd)
        assert all(abs(a + b - c) < D("1e-18") for a, b, c in zip(linear, quadratic, direct, strict=True))
        assert abs(sum(direct) - D(str(row["oracle_difference"]))) < D("1e-9")
        results.append((linear, quadratic, odd_products))
    linear_gap, quadratic_gap, odd_gap = (
        [a - b for a, b in zip(left, right, strict=True)] for left, right in zip(*results, strict=True)
    )
    total = sum(linear_gap) + sum(quadratic_gap)
    assert abs(total) > D("0.1")
    contribution_rows = []
    for i, change in enumerate(linear_gap):
        day_index, field = divmod(i, 32)
        group = ("north_temperature" if field < 15 else "north_salinity" if field < 30
                 else "atlantic_heat_transport" if field == 30 else "overturning")
        level = field % 15 if field < 30 else None
        scale = weights[i]
        contribution_rows.append(dict(day=parent["days"][day_index], group=group, level_bottom_up=level,
                                      fixed_linear_gap=float(change), quadratic_gap=float(quadratic_gap[i]),
                                      observation_product_gap=float(odd_gap[i]), normalization_scale=float(scale),
                                      uses_scale_floor=scale == D("0.001")))
    evidence = dict(
        status="verified_observation_loss_partition",
        parent=dict(path=PARENT, sha256=PARENT_SHA256),
        producer_sha256=sha256(Path(__file__)),
        radius_order=[row["radius"] for row in parent["comparisons"]],
        total_centered_gap=float(total), fixed_linear_gap=float(sum(linear_gap)),
        quadratic_gap=float(sum(quadratic_gap)),
        absolute_quadratic_gap_bound=float(sum(map(abs, quadratic_gap))),
        contributions=sorted(contribution_rows, key=lambda row: abs(row["fixed_linear_gap"]), reverse=True),
        new_ocean_steps=0, new_ocean_products=0,
    )
    with output.open("x") as stream:
        json.dump(evidence, stream, indent=2)
        stream.write("\n")
    print({name: evidence[name] for name in ("total_centered_gap", "fixed_linear_gap", "quadratic_gap")})
    print(evidence["contributions"][:4])


if __name__ == "__main__":
    main(ROOT / "published-inverse-loss-partition-v1.json")
