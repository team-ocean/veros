"""Certify a negative TKE witness over the saved linear residual region."""

from fractions import Fraction
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import time

import numpy as np

from prepared_linear_span_v1 import ROOT, SPEC, checked, read_ref, reconstruct


PREFIX = "prepared-linear-span-tke-envelope-v1"


def exact(value):
    return Fraction(float(value))


def certify(spec):
    linear = json.loads(checked(SPEC, spec["linear_spec_sha256"]).read_text())
    rhs, scale, pairs, fields = reconstruct(linear)
    span = json.loads(checked(spec["span"], spec["span_sha256"]).read_text())
    prior = json.loads(checked(spec["prior_witness"], spec["prior_witness_sha256"]).read_text())
    parent = json.loads(checked(linear["parent"], linear["parent_sha256"]).read_text())
    assert span["outcome"] == "candidate_below_gate" and span["original_relative_threshold"] == 0.1
    assert prior["all_armijo_multipliers_fail_current_tke"] and len(prior["trials"]) == 16
    coordinate = prior["witness_packed_coordinate"]
    offset = 0
    for field in fields:
        if field["field"] == "tke":
            break
        offset += field["coordinates"]
    assert field["field"] == "tke" and field["packing_verified"]
    assert offset <= coordinate < offset + field["coordinates"] and (coordinate - offset) % 3 == 0
    unit = exact(field["physical_scale"])
    assert unit > 0
    with np.load(read_ref(parent["restart"]), allow_pickle=False) as archive:
        origin = exact(archive["state"][coordinate])
    assert float(origin * unit) == prior["witness_original"] and origin < 0
    objective = tuple(exact(direction[coordinate]) for direction, _ in pairs)
    threshold = exact(scale) * exact(span["original_relative_threshold"])
    support = [row["coordinate"] for row in span["dual_certificate"]]
    assert len(set(support)) == 3
    inequalities = []
    for index in support:
        axis = tuple(exact(d[index]) - exact(jd[index]) for d, jd in pairs)
        for sign in (-1, 1):
            inequalities.append(dict(coordinate=index, sign=sign, a=tuple(sign * value for value in axis),
                                     b=threshold + sign * exact(rhs[index])))

    upper = None
    for row, other in combinations(inequalities, 2):
        x, y = row["a"]
        z, w = other["a"]
        determinant = x * w - y * z
        if determinant == 0:
            continue
        a = (w * objective[0] - z * objective[1]) / determinant
        b = (x * objective[1] - y * objective[0]) / determinant
        if min(a, b) < 0:
            continue
        assert (a * x + b * z, a * y + b * w) == objective
        bound = a * row["b"] + b * other["b"]
        if upper is None or bound < upper:
            upper = bound
            certificate = [(value, weight) for value, weight in ((row, a), (other, b))]
    result = dict(status="inconclusive", witness_packed_coordinate=coordinate, origin_tke=float(origin * unit),
                  saved_relative_residual_limit=span["original_relative_threshold"],
                  exact_witness_direction=[str(value) for value in objective],
                  exact_origin=str(origin), exact_tke_scale=str(unit))
    if upper is not None:
        tke_bound = unit * (origin + max(Fraction(0), upper))
        result.update(
            status="verified_span_exclusion" if tke_bound < 0 else "inconclusive",
            exact_increment_bound=str(upper), exact_current_slot_tke_bound=str(tke_bound),
            all_multiplier_tke_upper_bound=math.nextafter(float(tke_bound), math.inf),
            dual_certificate=[
                dict(coordinate=row["coordinate"], sign=row["sign"], exact_weight=str(weight),
                     exact_coefficients=[str(value) for value in row["a"]], exact_rhs=str(row["b"]))
                for row, weight in certificate
            ],
        )
    return result


def main(output):
    started = time.monotonic()
    spec_path = ROOT / f"{PREFIX}-specification.json"
    spec = json.loads(spec_path.read_text())
    result = certify(spec)
    result.update(seconds=time.monotonic() - started, new_ocean_steps=0, new_ocean_products=0,
                  specification_sha256=hashlib.sha256(spec_path.read_bytes()).hexdigest(),
                  producer_sha256=spec["producer_sha256"])
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["status"], result.get("all_multiplier_tke_upper_bound"))


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
