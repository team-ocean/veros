"""Bound the accuracy a derivative needs to pass the original work checks."""

from decimal import Decimal, localcontext
import hashlib
import json
from math import ulp
from pathlib import Path
from sys import float_info
from time import perf_counter

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-common-taylor-precision-v1"


def reference(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def load(record):
    assert record == reference(record["path"]), record["path"]
    return json.loads(Path(record["path"]).read_text())


def maximum(interval):
    return max(map(abs, interval))


def minimum(interval):
    lo, hi = interval
    return max(Decimal(0), lo, -hi)


def subtract(a, b):
    return a[0] - b[1], a[1] - b[0]


def interval(center, radius):
    return center - radius, center + radius


def work_bounds(values):
    nominal = sum(Decimal.from_float(value) for value in values)
    # The saved number is the rounded independent pressure-density quadrature.
    # Also allow the existing 0.01 J difference from the accepted root per step.
    radius = sum(Decimal(".01") + Decimal.from_float(ulp(value)) / 2 for value in values)
    return nominal, interval(nominal, radius)


def examine(works, earlier):
    large, small = Decimal(".001"), Decimal(".0003")
    scales = (large, small)
    epsilon = Decimal.from_float(float_info.epsilon)
    ratio = (large / small) ** Decimal("1.8")
    centered = {h: tuple(x / (2 * h) for x in subtract(works[h][1], works[-h][1])) for h in scales}
    nominal = {h: (works[h][0] - works[-h][0]) / (2 * h) for h in scales}
    # This slope comes from the same finite samples. It is a witness of
    # feasibility only. An independent derivative is still required.
    trial = (nominal[small] * large**2 - nominal[large] * small**2) / (large**2 - small**2)
    limits = {"slope sign": abs(trial)}
    residuals = {}
    old_slope_gaps = {}
    for h in scales:
        frac = Decimal(".002")
        absolute = Decimal("1e-8")
        limits[f"centered {h}"] = (
            absolute + frac * abs(trial) - maximum(subtract(centered[h], (trial, trial)))
        ) / (1 + frac)
        old_slope_gaps[str(h)] = (
            minimum(subtract(centered[h], (earlier, earlier))) - (absolute + frac * abs(earlier))
        )
        for delta in (h, -h):
            effect = subtract(works[delta][1], works[0][1])
            correction = delta * trial
            residual = subtract(effect, (correction, correction))
            residuals[delta] = residual
            limits[f"resolved {delta}"] = (minimum(residual) - 500 * epsilon * maximum(works[0][1])) / h
            limits[f"useful {delta}"] = (Decimal(".1") * minimum(effect) - maximum(residual)) / h
    for sign in (-1, 1):
        limits[f"Taylor order {sign}"] = (
            minimum(residuals[sign * large]) - ratio * maximum(residuals[sign * small])
        ) / (large + ratio * small)
    limiting_condition = min(limits, key=limits.get)
    width = limits[limiting_condition]
    return {
        "trial_from_finite_samples_J": str(trial),
        "open_radius_guaranteed_J": str(width) if width > 0 else None,
        "open_relative_radius_guaranteed": str(width / abs(trial)) if width > 0 else None,
        "limiting_condition": limiting_condition,
        "earlier_fixed_exterior_slope_J": str(earlier),
        "earlier_minimum_centered_miss_beyond_tolerance_J": {h: str(gap) for h, gap in old_slope_gaps.items()},
    }


def main():
    begin = perf_counter()
    spec_path = B / f"{STEM}-specification.json"
    spec = json.loads(spec_path.read_text())
    assert spec["producer"] == reference(__file__)
    signed = load(spec["signed_work"])
    earlier = load(spec["fixed_exterior_tangent"])
    old_test = Path(spec["original_criteria"]["path"])
    assert spec["original_criteria"] == reference(old_test)
    assert signed["verified"] and signed["aligned_native_control_cases"] == 5
    assert earlier["two_live_coupled_interval_derivatives_verified"]
    values = {}
    for beta, phases in signed["work_pair_results"].items():
        values[Decimal(beta)] = {}
        for phase, record in phases.items():
            pair = load(record)
            assert pair["status"] == "verified"
            independent = [
                row for row in pair["checks"] if row["name"] == "original independent pressure-density mixing work"
            ]
            assert len(independent) == 2 and all(row["passed"] for row in independent)
            values[Decimal(beta)][phase] = {row["side"]: row["audit"]["work_J"] for row in pair["columns"]}
    results = {}
    with localcontext() as context:
        context.prec = 80
        for horizon, steps in {"first": ("first",), "second": ("second",), "cumulative": ("first", "second")}.items():
            results[horizon] = {}
            for side in ("west", "east"):
                works = {
                    beta: work_bounds([per_phase[step][side] for step in steps])
                    for beta, per_phase in values.items()
                }
                results[horizon][side] = examine(works, Decimal(earlier["work_sensitivity"][side][horizon]))
    rows = [row for horizon in results.values() for row in horizon.values()]
    result = dict(
        specification=reference(spec_path),
        independent_sensitivity_verified=False,
        feasible_with_original_work_tolerance=all(row["open_radius_guaranteed_J"] for row in rows),
        previous_derivative_fails_centered_checks=sum(
            Decimal(gap) > 0 for row in rows for gap in row["earlier_minimum_centered_miss_beyond_tolerance_J"].values()
        ),
        observations=results,
        native_steps=0,
        seconds=perf_counter() - begin,
    )
    output = B / f"{STEM}.json"
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
