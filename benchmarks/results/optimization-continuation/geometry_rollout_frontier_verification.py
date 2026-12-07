"""Recompute the early geometry secants from saved complete native states."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np
from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).resolve().parent
output = root / "geometry-rollout-frontier-verification.json"
assert not output.exists()
parent_path = root / "geometry-trajectory-rollout-frontier/result.json"
parent = json.loads(parent_path.read_text())
assert parent["status"] == "measured" and not parent["completed_case"]
started = time.perf_counter()
evidence = []


def bound(record):
    path = Path(record["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], path
    evidence.append(record)
    return path


bound(dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()))
bound(parent["producer"])
bound(parent["parent"])
rows = []
for model, day in (("coarse", 4), ("fine", 1)):
    records = {item["role"]: item for item in parent["snapshots"] if item["model"] == model}
    assert len(records) == 6 and all(item["day"] == day for item in records.values())
    with np.load(bound(records["base"])) as archive:
        base = archive["tke"]
        wet = archive["maskW"]
    with np.load(bound(records["tangent"])) as archive:
        tangent = archive["tke"]
    for scale in ("1e-5", "1e-7"):
        epsilon = float(scale)
        with np.load(bound(records["plus-" + scale])) as a, np.load(bound(records["minus-" + scale])) as b:
            measured = next(
                row for row in parent["measurements"]
                if row["model"] == model and row["day"] == day and row["epsilon"] == epsilon
            )
            for name, metric in measured["fields"].items():
                with np.load(records["tangent"]["path"]) as archive:
                    product = archive[name]
                secant = (a[name] - b[name]) / (2 * epsilon)
                error = float(np.linalg.norm(secant - product))
                norm = float(np.linalg.norm(product))
                relative = error / max(norm, float(np.linalg.norm(secant)), 1e-30)
                assert relative == metric["relative_error"]
                assert bool(np.isfinite(secant).all() and error <= 2e-3 * norm + 1e-8) == metric["passed"]
            plus, minus = a["tke"], b["tke"]
        error = (plus - minus) / (2 * epsilon) - tangent
        index = np.unravel_index(np.argmax(abs(error)), error.shape)
        crossing = ((plus > 0) != (minus > 0)) & wet[..., None]
        rows.append(dict(
            model=model,
            day=day,
            epsilon=epsilon,
            all_prognostic_fields_passed=all(item["passed"] for item in measured["fields"].values()),
            active_tke_sign_crossings=int(np.count_nonzero(crossing)),
            largest_tke_error=dict(
                index=list(index),
                base=float(base[index]),
                plus=float(plus[index]),
                minus=float(minus[index]),
                tangent=float(tangent[index]),
                secant_error=float(error[index]),
            ),
        ))
assert all(row["all_prognostic_fields_passed"] == (row["epsilon"] == 1e-7) for row in rows)
assert all(row["active_tke_sign_crossings"] == 0 for row in rows if row["epsilon"] == 1e-7)
write_result(output, dict(
    status="passed",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    evidence=evidence,
    measurements=rows,
    field_tolerances=dict(rtol=2e-3, atol=1e-8),
    new_ocean_steps=0,
    completed_case=False,
    scalar_thirty_day_gate_passed=False,
    scope="Saved-state reconstruction verifies early paired-field mismatches and scale-dependent TKE sign "
    "crossings. Both models pass the smaller scale at the recorded boundary. These endpoint comparisons "
    "do not distinguish a local step defect from propagated incoming error or prove a unique mechanism "
    "for the failed thirty-day scalar derivative. No alternate physics is adopted.",
    seconds=time.perf_counter() - started,
))
