"""Bound the best native residual in the span of two archived corrections."""

from fractions import Fraction
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linprog


ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "prepared-linear-span-v1-specification.json"
OUTPUT = ROOT / "prepared-linear-span-v1.json"


def checked(path, expected):
    path = ROOT / path
    with path.open("rb") as source:
        assert hashlib.file_digest(source, "sha256").hexdigest() == expected, path
    return path


def read_ref(ref):
    return checked(ref["path"], ref["sha256"])


def infinity_norm(array):
    return float(np.max(np.abs(array)))


def reconstruct(spec):
    parent = json.loads(checked(spec["parent"], spec["parent_sha256"]).read_text())
    verified = json.loads(checked(spec["verification"], spec["verification_sha256"]).read_text())
    assert verified["parent"]["sha256"] == spec["parent_sha256"]
    assert verified["status"] == "passed" and parent["restart_map_bitwise_equal"] and parent["native_product_verified"]
    assert not verified["prepared_state_gate_passed"]
    with np.load(read_ref(parent["restart"]), allow_pickle=False) as saved:
        rhs = saved["value"] - saved["state"]
    scale = infinity_norm(rhs)
    assert scale == parent["initial_state_residual"] > 0 and rhs.ndim == 1
    pairs = []
    for entry, verdict in zip(parent["methods"], verified["methods"], strict=True):
        with np.load(read_ref(entry["arrays"]), allow_pickle=False) as saved:
            assert np.array_equal(rhs, saved["rhs"])
            direction, product = saved["solution"], saved["native_product"]
        assert direction.shape == product.shape == rhs.shape
        assert direction.dtype == product.dtype == rhs.dtype == np.float64
        residual = infinity_norm(direction - product - rhs) / scale
        assert residual == verdict["residual"] == entry["native_residual"]
        assert not verdict["newton_admission"] and not entry["line_search"]
        pairs.append((direction, product))
    assert len(pairs) == 2 and [entry["degree"] for entry in parent["methods"]] == [1, 4]
    partition_ref = next(ref for ref in parent["parents"] if Path(ref["path"]).name == "global-seasonal-residual-fields.json")
    fields = json.loads(read_ref(partition_ref).read_text())["fields"]
    assert sum(field["coordinates"] for field in fields) == len(rhs)
    return rhs, scale, pairs, fields


def restricted_program(a, rhs, limit):
    rows = {int(np.argmax(abs(col))) for col in (rhs, *a.T, *(a - rhs[:, None]).T)}
    for iteration in range(1, limit + 1):
        index = sorted(rows)
        n = len(index)
        signed_a = np.concatenate((a[index], -a[index]))
        result = linprog(
            [0.0, 0.0, 1.0],
            A_ub=np.column_stack((signed_a, -np.ones(2 * n))),
            b_ub=np.r_[rhs[index], -rhs[index]],
            bounds=[(None, None), (None, None), (0.0, None)],
            method="highs",
            options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
        )
        assert result.success, result.message
        defect = a @ result.x[:2] - rhs
        worst = int(np.argmax(abs(defect)))
        if abs(defect[worst]) - result.x[2] <= 1e-9:
            support = [divmod(int(slot), n) for slot in np.flatnonzero(result.ineqlin.marginals < -1e-12)]
            return result.x[:2], [(index[i], 1 - 2 * half) for half, i in support], iteration, n
        assert worst not in rows, "Restricted solver did not satisfy an active row"
        rows.add(worst)
    raise RuntimeError("Constraint generation exhausted its configured limit")


def dual_certificate(pairs, rhs, scale, support):
    def exact(value):
        return Fraction(float(value))

    columns = [
        tuple(sign * (exact(direction[i]) - exact(product[i])) for direction, product in pairs)
        for i, sign in support
    ]
    best = None
    for subset in combinations(range(len(support)), 3):
        x, y = zip(*(columns[j] for j in subset), strict=True)
        cross = (
            x[1] * y[2] - x[2] * y[1],
            x[2] * y[0] - x[0] * y[2],
            x[0] * y[1] - x[1] * y[0],
        )
        total = sum(cross)
        if not total:
            continue
        weights = [w / total for w in cross]
        if any(w < 0 for w in weights):
            continue
        assert sum(weights) == 1 and sum(w * a for w, a in zip(weights, x, strict=True)) == 0
        assert sum(w * a for w, a in zip(weights, y, strict=True)) == 0
        rows = [support[j] for j in subset]
        bound = -sum(w * sign * exact(rhs[i]) for w, (i, sign) in zip(weights, rows, strict=True)) / exact(scale)
        if best is None or bound > best[0]:
            best = bound, rows, weights
    assert best is not None, "No exact dual certificate on the restricted solver's support"
    return best


def primal_bound(pairs, coefficients, rhs, scale):
    dtype = np.longdouble
    assert np.finfo(dtype).nmant >= 63
    coefficients = np.asarray(coefficients, dtype=dtype)
    rounding = 16 * np.finfo(dtype).eps
    upper, direction_norm, worst = dtype(0), dtype(0), 0
    for start in range(0, len(rhs), 65536):
        block = slice(start, start + 65536)
        b = rhs[block].astype(dtype)
        error = -b
        magnitude = abs(b)
        combined_direction = np.zeros_like(b)
        for coefficient, (direction, product) in zip(coefficients, pairs, strict=True):
            d = direction[block].astype(dtype)
            jd = product[block].astype(dtype)
            combined_direction += coefficient * d
            error += coefficient * (d - jd)
            magnitude += abs(coefficient) * (abs(d) + abs(jd))
        bounded = abs(error) + rounding * magnitude
        i = int(np.argmax(bounded))
        if bounded[i] > upper:
            upper, worst = bounded[i], start + i
        direction_norm = max(direction_norm, np.max(abs(combined_direction)))
    return math.nextafter(float(upper / dtype(scale)), math.inf), float(direction_norm), worst


def main():
    assert not OUTPUT.exists()
    started = time.monotonic()
    spec = json.loads(SPEC.read_text())
    rhs, scale, pairs, fields = reconstruct(spec)
    a = np.column_stack([(direction - product) / scale for direction, product in pairs])
    coefficients, support, iterations, row_count = restricted_program(
        a, rhs / scale, spec["budget"]["max_restricted_linear_programs"]
    )
    exact_lower, rows, weights = dual_certificate(pairs, rhs, scale, support)
    lower = math.nextafter(float(exact_lower), -math.inf)
    upper, direction_norm, worst = primal_bound(pairs, coefficients, rhs, scale)
    assert 0 <= upper - lower <= 1e-8
    field_ends = np.cumsum([field["coordinates"] for field in fields])

    def field_at(i):
        which = int(np.searchsorted(field_ends, i, side="right"))
        return fields[which]["field"]

    gate = 0.1
    outcome = "candidate_below_gate" if upper < gate else "span_excluded" if lower >= gate else "inconclusive"
    result = dict(
        status="verified_bound",
        outcome=outcome,
        coordinates=len(rhs),
        rhs_infinity_norm=scale,
        primal_coefficients=coefficients.tolist(),
        original_direction_norms=[infinity_norm(direction) for direction, _ in pairs],
        combined_direction_norm=direction_norm,
        lower_bound=lower,
        upper_bound=upper,
        primal_worst_coordinate=worst,
        primal_worst_field=field_at(worst),
        dual_certificate=[
            dict(coordinate=i, field=field_at(i), sign=sign, weight=float(w), exact_weight=str(w))
            for (i, sign), w in zip(rows, weights, strict=True)
        ],
        restricted_programs=iterations,
        active_coordinate_count=row_count,
        original_relative_threshold=gate,
        original_root_accepted=False,
        new_ocean_steps=0,
        new_ocean_products=0,
        seconds=time.monotonic() - started,
        producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        specification_sha256=hashlib.sha256(SPEC.read_bytes()).hexdigest(),
    )
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("outcome", "lower_bound", "upper_bound", "seconds")}))


if __name__ == "__main__":
    main()
