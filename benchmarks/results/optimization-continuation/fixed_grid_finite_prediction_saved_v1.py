"""Check the finite-prediction comparisons with decimal profile arithmetic."""

from decimal import Decimal as D, localcontext
from itertools import combinations
import json
import math
from pathlib import Path
import time

from published_directional_ordinary_v1 import ROOT, sha256


PREFIX = "fixed-grid-finite-prediction-v1"


def load(name, parse_float=float):
    return json.loads((ROOT / name).read_text(), parse_float=parse_float)


def flatten(array):
    return [value for tracer in array for region in tracer for value in region]


def main(output):
    started = time.monotonic()
    spec_name, decision_name, guard_name = [f"{PREFIX}-{suffix}.json" for suffix in ("specification", "decision", "guard")]
    spec, decision, guard = map(load, (spec_name, decision_name, guard_name))
    assert not guard.get("returncode") and not guard.get("stop_reason")
    assert decision["specification_sha256"] == sha256(ROOT / spec_name)
    assert decision["producer_sha256"] == sha256(ROOT / "fixed_grid_finite_prediction_v1.py")
    assert decision["sources"] == spec["sources"] and not decision["original_fitting_admitted"]
    src = {}
    for key, entry in spec["sources"].items():
        assert sha256(ROOT / entry["name"]) == entry["digest"]
        src[key] = load(entry["name"], parse_float=lambda token: D.from_float(float(token)))

    original, audit, candidate = [src[key] for key in ("original_spec", "audit", "candidate")]
    audit_center = next(row for row in audit["evaluations"] if row.get("label") == "admission-ordinary")
    endpoint = next(row for row in src["endpoints"]["trajectories"] if row["coordinate"] == original["bounds"][0])
    audit_nodes = {h: next(row for row in audit["evaluations"] if abs(row["coordinate"] - audit_center["coordinate"] - h) < D("1e-15"))
                   for h in original["FD_scales"]}
    candidate_nodes = {item["epsilon"]: item["responses"]["plus"] for item in candidate["FD"]}
    target = next(row["profiles"] for row in src["reference"]["samples"] if row["day"] == 30)
    weights = [original["comparison_units"][name] for name in ("temperature_K", "salinity_g_kg") for _ in range(8)]
    rtol, atol = [original["numerical_criteria"][name] for name in ("FD_rtol", "FD_atol")]
    locations = [("audit", audit_center, audit["derivative_audits"][0]["profile_tangent"], audit_nodes),
                 ("candidate", endpoint, candidate["candidate_native"]["profile_JVP"], candidate_nodes)]
    verified = 0
    with localcontext() as ctx:
        ctx.prec = 48
        for label, base, tangent, nodes in locations:
            center = flatten(base["profiles"])
            g = flatten(tangent)
            scaled_target = [value / scale for value, scale in zip(flatten(target), weights)]

            def score(profile):
                return sum((value / scale - ref)**2 for value, scale, ref in zip(profile, weights, scaled_target)) / 16

            for row, test in zip(decision[label]["holdouts"], spec["holdouts"], strict=True):
                step = D.from_float(test["test_step"])
                assert step == D.from_float(row["step"])
                training = [D.from_float(value) for value in test["training_steps"]]
                assert training == [D.from_float(value) for value in row["training_steps"]]
                actual = flatten(nodes[step]["profiles"])
                fitted = [flatten(nodes[h]["profiles"]) for h in training]
                denom = sum(h * h for h in training)
                quad = [b + step * t + step**2 / denom * sum(f[i] - b - h * t for f, h in zip(fitted, training))
                        for i, (b, t) in enumerate(zip(center, g))]
                observed_change = score(actual) - score(center)
                quadrature_change = score(quad) - score(center)
                for key, value in (("observed_score_change", observed_change), ("predicted_score_change", quadrature_change)):
                    assert math.isclose(float(value), row["quadratic"][key], rel_tol=1e-8, abs_tol=1e-13)
                assert row["quadratic"]["same_direction"] == (observed_change * quadrature_change > 0)
                score_ratio = abs(quadrature_change - observed_change) / (atol * step + rtol * abs(quadrature_change))
                assert math.isclose(float(score_ratio), row["quadratic"]["scalar_error_over_budget"], rel_tol=1e-8)
                observed_secant = [(a - b) / h / step for a, b, h in zip(actual, center, weights)]
                predicted_secant = [(q - b) / h / step for q, b, h in zip(quad, center, weights)]
                tangent_scaled = [t / w for t, w in zip(g, weights)]
                ratios = []
                prediction_ratios = []
                for start in range(0, 16, 4):
                    d = tangent_scaled[start:start + 4]
                    s = observed_secant[start:start + 4]
                    q = predicted_secant[start:start + 4]
                    # Gram determinant via pairwise wedge products.
                    perpendicular = (sum((d[i] * s[j] - d[j] * s[i])**2 for i, j in combinations(range(4), 2)) /
                                     sum(value**2 for value in d)).sqrt()
                    allowance = (atol + rtol * sum(value**2 for value in s).sqrt()) / (1 - rtol)
                    ratios.append(float(perpendicular / allowance))
                    distance = sum((a - b)**2 for a, b in zip(q, s)).sqrt()
                    prediction_ratios.append(float(distance / (atol + rtol * sum(value**2 for value in q).sqrt())))
                recorded = flatten([row["best_groupwise_rescaling_residual_over_generous_budget"]])
                assert all(math.isclose(a, b, rel_tol=1e-8) for a, b in zip(ratios, recorded, strict=True)), (label, step, ratios, recorded)
                assert sum(ratio > 1 for ratio in ratios) == row["groups_excluding_any_tangent_rescaling"]
                recorded = flatten([row["quadratic"]["group_error_over_budget"]])
                assert all(math.isclose(a, b, rel_tol=1e-8) for a, b in zip(prediction_ratios, recorded, strict=True))
                assert row["quadratic"]["within_comparison_budgets"] == (max(prediction_ratios) <= 1 and score_ratio <= 1)
                verified += 1
    assert verified == 4
    result = dict(status="independently_verified_finite_prediction_comparison", verified_holdouts=verified,
                  new_ocean_steps=0, new_ocean_products=0,
                  arithmetic="48-digit decimal evaluation of the same archived binary64 inputs. Exact decimal parsing of the JSON spellings changed one audit projection ratio from 2.02920899 to 2.02920890 in the verifier preflight.",
                  primary_guarded_seconds=guard["resource_budget"]["seconds"], seconds=time.monotonic() - started,
                  sources={name: sha256(ROOT / name) for name in (spec_name, decision_name, guard_name)},
                  verifier_sha256=sha256(Path(__file__)))
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-verification.json")
