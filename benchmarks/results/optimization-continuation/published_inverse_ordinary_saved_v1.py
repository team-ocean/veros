"""Verify the frozen ordinary loss and finite-difference admission from saved observations."""

from decimal import Decimal as D
import json
from pathlib import Path

from published_directional_v1 import ROOT, TOPOLOGY, sha256


PREFIX = "published-inverse-ordinary-v1"


def decimal(value):
    return D(str(value))


def main(output):
    names = (f"{PREFIX}-specification.json", f"{PREFIX}/result.json", f"{PREFIX}-guard.json")
    spec, raw, guard = [json.loads((ROOT / name).read_text()) for name in names]
    source_path = ROOT / spec["published_source"]
    assert sha256(source_path) == spec["published_source_sha256"]
    source = json.loads(source_path.read_text())
    assert "returncode" not in guard and raw["status"] == "ordinary_compared" and raw["phase"] == "complete"
    assert raw["config"]["neutral_policy"] == "nonstable" and raw["runtime"] == source["runtime"]
    assert guard["public_head"] == source["published_research_head"]
    assert guard["gpu_extension_sha256"] == source["gpu_extension_sha256"]
    assert sha256(ROOT / "published_inverse_ordinary_v1.py") == spec["producer_sha256"]
    paths = raw["paths"]
    radius_labels = [format(sign * radius, ".0e") for radius in spec["radii"] for sign in (-1, 1)]
    assert set(paths) == {"base", "truth", *radius_labels}
    for label, path in paths.items():
        assert [row["day"] for row in path["boundaries"]] == spec["boundaries"]
        if label in radius_labels:
            assert path["initial_topology"] == paths["base"]["initial_topology"]
        for row, base in zip(path["boundaries"], paths["base"]["boundaries"], strict=True):
            assert len(row["field_digests"]) == len(base["field_digests"]) == 137
            assert len(row["public_observations"]) == len(row["reference_observations"]) == 32
            if label in radius_labels:
                assert all(row["field_digests"][name] == base["field_digests"][name] for name in TOPOLOGY)
            for value, reference in zip(row["public_observations"], row["reference_observations"], strict=True):
                loss = abs(decimal(value) - D(reference))
                assert loss <= decimal(spec["observation_oracle_atol"]) + abs(D(reference)) * decimal(spec["observation_oracle_rtol"])
    assert raw["native_steps"] == spec["budget"]["native_steps"] == len(paths) * spec["boundaries"][-1]
    losses, terms = {}, {}
    for label, field in (("public", "public_observations"), ("oracle", "reference_observations")):
        convert = D.from_float if label == "public" else D
        flattened = {
            name: [convert(value) for row in path["boundaries"] for value in row[field]]
            for name, path in paths.items()
        }
        goal = flattened["truth"]
        weights = [max(D("0.001"), abs(t - b)) for t, b in zip(goal, flattened["base"], strict=True)]
        losses[label] = {}
        for name, values in flattened.items():
            residuals = [(v - t) / w for v, t, w in zip(values, goal, weights, strict=True)]
            calculated = sum(value * value for value in residuals) / len(residuals)
            assert abs(calculated - D(paths[name][label + "_loss"])) <= D("4e-15")
            losses[label][name] = calculated
            if label == "oracle":
                terms[name] = [value * value / len(residuals) for value in residuals]

    rtol, atol = decimal(spec["ordinary_rtol"]), decimal(spec["ordinary_atol"])
    intervals, contributions = [], []
    for row in raw["comparisons"]:
        scale = row["radius"]
        label = format(scale, ".0e")
        public, oracle = ((by_label[label] - by_label["-" + label]) / (2 * decimal(scale))
                          for by_label in losses.values())
        assert abs(public - decimal(row["public_difference"])) < D("1e-9")
        assert abs(oracle - decimal(row["oracle_difference"])) < D("1e-9")
        # Allow either evaluation and its recorded numerical loss envelope.
        buffer = decimal(row["loss_evaluation_error_bound"]) + D("1e-9")
        low, high = min(public, oracle) - atol - buffer, max(public, oracle) + atol + buffer
        intervals.append((low / (1 + rtol if low >= 0 else 1 - rtol),
                          high / (1 - rtol if high >= 0 else 1 + rtol)))
        centered_terms = [(p - m) / (2 * decimal(scale)) for p, m in zip(terms[label], terms["-" + label], strict=True)]
        groups = dict(north_temperature=slice(0, 15), north_salinity=slice(15, 30),
                      atlantic_heat_transport=slice(30, 31), overturning=slice(31, 32))
        contributions.append({
            str(day): {name: float(sum(centered_terms[32 * index:32 * (index + 1)][group]))
                       for name, group in groups.items()}
            for index, day in enumerate(spec["boundaries"])
        })
        assert abs(sum(centered_terms) - oracle) < D("1e-18")
    lower, upper = max(pair[0] for pair in intervals), min(pair[1] for pair in intervals)
    possible = lower <= upper
    status = "ordinary_derivative_candidate" if possible else "two_radius_derivative_excluded"
    summary = dict(
        status=status, public_head=guard["public_head"], neutral_policy=raw["config"]["neutral_policy"],
        days=spec["boundaries"], saved_native_steps=raw["native_steps"], native_product_calls=0,
        guarded_seconds=guard["resource_budget"]["seconds"], peak_process_mib=guard["resource_budget"]["sampled_peak_process_tree_mib"],
        comparisons=raw["comparisons"], conservative_derivative_interval=[float(lower), float(upper)],
        signed_derivative_contributions_by_radius=contributions,
        maximum_observation_oracle_discrepancy=max(row["maximum_oracle_discrepancy"] for path in paths.values() for row in path["boundaries"]),
        scope="Original thirty-day geometry inverse loss at two historical fallback radii on the pinned published source. The complete historical gradient ladder, adjusted response, and fit are separate gates.",
        sources={name: sha256(ROOT / name) for name in (*names, spec["historical_ordinary"], spec["historical_products"])},
    )
    with output.open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(Path(__file__).with_name(f"{PREFIX}-decision.json"))
