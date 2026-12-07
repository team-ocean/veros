"""Verify daily tracer updates and partition the two-radius layer gap."""

import json
from pathlib import Path

import numpy as np

from published_directional_ordinary_v1 import read
from published_directional_v1 import ROOT, sha256
from published_inverse_layer_budget_v1 import PREFIX, fixed_evidence


TERMS = ("advection", "neutral_and_skew", "vertical_mixing")
LD = np.longdouble


def main(output):
    spec_name = f"{PREFIX}-specification.json"
    raw_name, guard_name = f"{PREFIX}/result.json", f"{PREFIX}-guard.json"
    spec, raw, guard = [read(name) for name in (spec_name, raw_name, guard_name)]
    ordinary_spec, layer, archived, weight_report = fixed_evidence(spec)
    assert raw["status"] == "verified_daily_layer_replay" and "returncode" not in guard
    assert raw["new_ocean_steps"] == spec["budget"]["native_steps"] == 5 * spec["horizon"]
    assert raw["new_ocean_products"] == 0
    assert raw["specification_sha256"] == sha256(ROOT / spec_name)
    assert raw["producer_sha256"] == sha256(ROOT / "published_inverse_layer_budget_v1.py") == spec["producer_sha256"]
    ordinary_source = read(ordinary_spec["published_source"], ordinary_spec["published_source_sha256"])
    assert raw["runtime"] == ordinary_source["runtime"]
    assert guard["public_head"] == ordinary_source["published_research_head"]
    assert guard["gpu_extension_sha256"] == ordinary_source["gpu_extension_sha256"]
    details = weight_report["array_archive"]
    assert sha256(ROOT / details["path"]) == details["sha256"]
    with np.load(ROOT / details["path"], allow_pickle=False) as archive:
        weights = {label: archive[label] for label in raw["paths"]}
    base = weights["base"]
    mask = base > 0
    all_paths = {}
    largest_local, largest_cumulative, largest_observer = 0.0, 0.0, 0.0
    for label, row in raw["paths"].items():
        assert row["day"] == spec["horizon"] and row["exact_replay_days"] == spec["replay_days"]
        assert row["controls"] == archived["paths"][label]["controls"]
        item = row["array"]
        assert sha256(ROOT / item["path"]) == item["sha256"]
        with np.load(ROOT / item["path"], allow_pickle=False) as archive:
            data = {field: archive[field].astype(LD) for field in ("temperature", *TERMS)}
        temp = data["temperature"]
        assert np.isfinite(temp[:, mask]).all() and len(temp) == spec["horizon"] + 1
        assert all(data[name].shape == temp[1:].shape for name in TERMS)
        total = sum(data[name] for name in TERMS)
        remaining = np.diff(temp, axis=0) - total
        assert np.all(np.abs(remaining[:, mask]) <= spec["closure_atol_k"])
        cumulative = temp[1:] - temp[0] - np.cumsum(total, axis=0, dtype=LD)
        assert np.all(np.abs(cumulative[:, mask]) <= spec["closure_atol_k"] * spec["horizon"])
        largest_local = max(largest_local, float(np.max(np.abs(remaining[:, mask]))))
        largest_cumulative = max(largest_cumulative, float(np.max(np.abs(cumulative[:, mask]))))
        for day in spec["replay_days"]:
            frame = next(row for row in archived["paths"][label]["boundaries"] if row["day"] == day)
            saved = LD(frame["reference_observations"][layer["level_bottom_up"]]) * LD("0.05")
            error = abs(np.sum(weights[label] * temp[day]) - saved)
            assert error <= LD("1e-14")
            largest_observer = max(largest_observer, float(error))
        all_paths[label] = data

    def pairs(data):
        for radius in ordinary_spec["radii"]:
            a, b = [format(sign * radius, ".0e") for sign in (1, -1)]
            yield LD(radius), data[a], data[b], weights[a], weights[b]

    def gap(data):
        larger, smaller = [(p - m) / (2 * radius) for radius, p, m, _, _ in pairs(data)]
        return larger - smaller

    def weighted(array):
        return np.sum(array * base, axis=(-2, -1), dtype=LD)

    temperatures = {label: data["temperature"] for label, data in all_paths.items()}
    tracer_gap = weighted(gap(temperatures))
    weight_products, observed_products = [], []
    for radius, plus, minus, w_plus, w_minus in pairs(temperatures):
        absolute = np.sum(w_plus * plus - w_minus * minus, axis=(1, 2), dtype=LD) / (2 * radius)
        weight_effect = np.sum((w_plus - base) * plus - (w_minus - base) * minus, axis=(1, 2), dtype=LD) / (2 * radius)
        observed_products.append(absolute)
        weight_products.append(weight_effect)
    weight_gap = weight_products[0] - weight_products[1]
    observed_gap = observed_products[0] - observed_products[1]
    np.testing.assert_allclose(observed_gap, tracer_gap + weight_gap, rtol=0, atol=2e-12)
    np.testing.assert_allclose(observed_gap[-1], weight_report["observed_gap_k"], rtol=0, atol=1e-10)
    native_terms = {name: gap({label: data[name] for label, data in all_paths.items()}) for name in TERMS}
    weighted_terms = {name: weighted(array) for name, array in native_terms.items()}
    integrated = {name: values.sum(dtype=LD) for name, values in weighted_terms.items()}
    tracer_evolution = tracer_gap[-1] - tracer_gap[0]
    np.testing.assert_allclose(tracer_evolution, sum(integrated.values()), rtol=0, atol=2e-8)
    shares = {name: gap / tracer_evolution for name, gap in integrated.items()} if abs(tracer_evolution) > LD("2e-8") else {}
    focal = max(shares, key=shares.get) if shares else None
    focal_share = float(shares[focal]) if focal is not None else None
    if focal_share is not None and focal_share < spec["dominant_signed_fraction"]:
        focal = None
    switch_day = int(np.argmax(abs(np.diff(tracer_gap)))) + 1
    cells = []
    if focal is not None:
        spatial = native_terms[focal].sum(axis=0, dtype=LD) * base
        largest = np.argsort(abs(spatial).ravel())[-5:][::-1]
        frame = layer["source_frame"]
        assert sha256(Path(frame["path"])) == frame["sha256"]
        with np.load(frame["path"], allow_pickle=False) as archive:
            xs, ys = archive["value_xt"][2:-2], archive["value_yt"][2:-2]
        for index in largest:
            x, y = np.unravel_index(index, spatial.shape)
            cells.append(dict(owned_x=int(x), owned_y=int(y), lon=float((xs[x] + 180) % 360 - 180),
                              lat=float(ys[y]), signed_contribution_k=float(spatial[x, y])))
    result = dict(
        status="verified_layer_budget", native_steps=raw["new_ocean_steps"], native_products=0,
        guarded_seconds=guard["resource_budget"]["seconds"], max_local_budget_error_k=largest_local,
        max_cumulative_budget_error_k=largest_cumulative, max_observer_error_k=largest_observer,
        observed_gap_k=float(observed_gap[-1]), direct_weight_gap_k=float(weight_gap[-1]),
        day20_temperature_range_k={label: float(np.ptp(temp[-1][mask])) for label, temp in temperatures.items()},
        fixed_weight_tracer_gap_k=float(tracer_gap[-1]), initial_remap_gap_k=float(tracer_gap[0]),
        integrated_operator_gaps_k={name: float(value) for name, value in integrated.items()},
        budget_closure_in_gap_k=float(tracer_evolution - sum(integrated.values())),
        dominant_operator=focal, largest_signed_operator_share=focal_share,
        largest_daily_change=dict(day=switch_day, tracer_gap_change_k=float(tracer_gap[switch_day] - tracer_gap[switch_day - 1]),
                                  increments={name: float(values[switch_day - 1]) for name, values in weighted_terms.items()}),
        daily_fixed_weight_tracer_gap_k=tracer_gap.astype(float).tolist(),
        daily_direct_weight_gap_k=weight_gap.astype(float).tolist(),
        daily_operator_increments_k={name: values.astype(float).tolist() for name, values in weighted_terms.items()},
        largest_signed_operator_cells=cells,
        sources={name: sha256(ROOT / name) for name in (spec_name, raw_name, guard_name, spec["weight_result"])},
        verifier_sha256=sha256(Path(__file__)),
    )
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print({name: result[name] for name in (
        "status", "observed_gap_k", "direct_weight_gap_k", "initial_remap_gap_k", "integrated_operator_gaps_k",
        "dominant_operator", "largest_signed_operator_share", "largest_daily_change", "largest_signed_operator_cells")})


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
