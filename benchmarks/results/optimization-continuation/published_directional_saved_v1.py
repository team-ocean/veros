"""Reconstruct the directional decision from both frozen worker reports."""

from decimal import Decimal
import json

from published_directional_ordinary_v1 import frozen_inputs, read
from published_directional_v1 import ROOT, TOPOLOGY, sha256


def main():
    specification_name = "published-directional-ordinary-v1-specification.json"
    spec = read(specification_name)
    original, products, products_guard = frozen_inputs(spec)
    raw_name = "published-directional-ordinary-v1/result.json"
    guard_name = "published-directional-ordinary-v1-guard.json"
    ordinary, guard = read(raw_name), read(guard_name)
    assert "returncode" not in guard
    assert guard["public_head"] == products_guard["public_head"]
    assert ordinary["status"] == "completed" and ordinary["phase"] == "complete"
    assert ordinary["producer_sha256"] == spec["producer_sha256"]
    producer = ROOT / "published_directional_ordinary_v1.py"
    assert sha256(producer) == spec["producer_sha256"]
    assert sha256(ROOT / "published_directional_v1.py") == original["producer_sha256"]
    assert ordinary["new_ocean_steps"] == spec["budget"]["native_steps"] == 3
    assert ordinary["bitwise_replay_fields"] == products["bitwise_replay_fields"] == 137
    assert products["tangent_primal_bitwise_fields"] == 137
    assert ordinary["floating_fields"] == products["input_floating_count"] == 124
    assert ordinary["scale"] == spec["scale"] == original["scales"][1]
    cache_decision = read(original["cache_decision"], original["cache_decision_sha256"])
    assert products["reverse_cache_hit"]["key"] == cache_decision["seed"]["cache_key"]
    assert cache_decision["commit"] == guard["public_head"]

    rtol, atol = Decimal(str(original["rtol"])), Decimal(str(original["atol"]))
    jvp, vjp = Decimal(str(products["jvp"])), Decimal(str(products["vjp"]))
    first = products["scales"][0]
    first_plus, first_minus = Decimal(str(first["plus_delta"])), Decimal(str(first["minus_delta"]))
    deltas = []
    signs = ordinary["signs"]
    assert sorted(signs) == ["minus", "plus"]
    assert signs["plus"]["terms"].keys() == signs["minus"]["terms"].keys()
    for sign in ("plus", "minus"):
        row = signs[sign]
        assert row["fixed_topology"] == sorted(TOPOLOGY)
        assert row["unchanged_parameters"] == ["K_iso_0", "c_k"]
        terms = list(map(Decimal, row["terms"].values()))
        assert len(terms) == 124 and all(value.is_finite() for value in terms)
        delta = sum(terms)
        assert abs(delta - Decimal(row["delta"])) <= Decimal("5e-22")
        deltas.append(delta)
    first_centered = (first_plus - first_minus) / (2 * Decimal(str(first["scale"])))
    assert abs(first_centered - Decimal(str(first["centered"]))) < Decimal("1e-14")
    second_centered = (deltas[0] - deltas[1]) / (2 * Decimal(str(ordinary["scale"])))
    transpose_error = abs(jvp - vjp)
    centered_change = abs(first_centered - second_centered)
    stability_limit = (atol + rtol * abs(jvp)) / 4
    rows = []
    for radius, value in ((first["scale"], first_centered), (ordinary["scale"], second_centered)):
        errors = [abs(value - product) for product in (jvp, vjp)]
        limits = [atol + rtol * abs(product) for product in (jvp, vjp)]
        rows.append(dict(radius=radius, centered=float(value), jvp_error=float(errors[0]),
                         vjp_error=float(errors[1]), passes=all(x <= y for x, y in zip(errors, limits))))
    passed = all(row["passes"] for row in rows) and centered_change < stability_limit
    passed = passed and transpose_error <= atol + rtol * abs(vjp)
    sources = (specification_name, spec["directional_spec"], spec["products"], spec["products_guard"],
               raw_name, guard_name, original["legacy_difference"], original["cache_decision"])
    budgets = [item["resource_budget"] for item in (products_guard, guard)]
    result = dict(
        status="verified_one_step_geometry_direction" if passed else "failed_one_step_geometry_direction",
        public_head=guard["public_head"], rtol=float(rtol), atol=float(atol),
        bitwise_fields=137, floating_fields=124, jvp=float(jvp), vjp=float(vjp),
        transpose_error=float(transpose_error), radius_comparisons=rows, centered_change=float(centered_change),
        centered_change_limit=float(stability_limit), saved_native_step_count=9,
        guarded_seconds=sum(item["seconds"] for item in budgets),
        guarded_seconds_by_worker=[item["seconds"] for item in budgets],
        peak_process_mib=max(item["sampled_peak_process_tree_mib"] for item in budgets),
        sources={name: sha256(ROOT / name) for name in sources},
        original_timeout_preserved=True,
        scope="One global four-geometry-control direction on one native CUDA timestep, using the fixed historical terminal weights. The original source result and longer-horizon gates retain their previous decisions.",
    )
    destination = ROOT / "published-directional-v1-decision.json"
    with destination.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
