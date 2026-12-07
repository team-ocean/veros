"""Isolate the failed eddy stock precision from the physical donor equation."""
from pathlib import Path
import ast
import hashlib
import json
import os
import sys
import traceback
import time

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-eddy-precision-saved-v1"
SP = B / (STEM + "-specification.json")
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
L = np.longdouble
EPS = L(np.finfo(float).eps)
start = time.perf_counter()
report = dict(status="running", stage="admission", checks=[], native_steps=0, candidate_steps=0)


def ref(p):
    p = Path(p)
    with p.open("rb") as f:
        return dict(path=str(p), sha256=hashlib.file_digest(f, "sha256").hexdigest())


def checked(item):
    p = Path(item["path"])
    assert ref(p) == item, p
    return p


def save():
    report["seconds"] = time.perf_counter() - start
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(value, name):
    report["checks"].append(dict(name=name, passed=bool(value)))
    save()
    assert value, name


try:
    checked(SPEC["producer"])
    for source in SPEC["sources"]:
        checked(source)
    meta = json.loads(checked(SPEC["historical"]).read_text())
    settings = meta["response_settings"]
    with np.load(checked(SPEC["state"]), allow_pickle=False) as f:
        archive = dict(f)
    physical_failure = json.loads(checked(SPEC["rejected_signed_opening"]).read_text())
    instrumented_failure = json.loads(checked(SPEC["observed_run"]).read_text())
    check(physical_failure["status"] == instrumented_failure["status"] == "failed",
          "keep both native failures")
    check("same physical donor debit" in physical_failure["error"]
          and "observing the implicit systems preserves" in instrumented_failure["error"],
          "preserve the failed energy and exact-observation checks")
    stages = ("eddy_system_ordinary", "eddy_system_paired", "eddy_stock_comparison")
    with np.load(checked(instrumented_failure["boundaries"]), allow_pickle=False) as f:
        captures = {stage: {key.removeprefix(stage+"_"): f[key] for key in f.files if key.startswith(stage+"_")}
                    for stage in stages}
    with np.load(checked(physical_failure["boundaries"]), allow_pickle=False) as f:
        original = {key.removeprefix("eddy_stock_comparison_"): f[key]
                    for key in f.files if key.startswith("eddy_stock_comparison_")}
    eps = np.finfo(float).eps
    for name, instrumented in captures["eddy_stock_comparison"].items():
        if instrumented.dtype.kind == "f":
            check(np.all(abs(instrumented-original[name]) <= 500*eps*abs(original[name])),
                  "the retained observation change is within the original representability check")
    pair = ((29,5), (30,5))
    report["stage"] = "independent saved eddy precision"
    save()
    sys.path.insert(0, SPEC["mpmath_path"])
    import mpmath as mp
    from eos5_column_reference_v2 import exact

    mp.mp.dps = 80
    dt, tr, rho = (exact(settings[key]) for key in ("dt_mom", "dt_tracer", "rho_0"))
    saved = captures["eddy_stock_comparison"]
    columns = []
    for i, (x, y) in enumerate(pair):
        select = archive["maskW"][x, y]
        width = [exact(value) for value in archive["dzw"][select]]
        width[-1] /= 2
        water_mass = [w * rho * exact(archive["area_t"][x, y]) for w in width]
        ordinary, paired = (captures["eddy_system_" + name] for name in ("ordinary", "paired"))
        for key in ("delta", "rhs", "coefficient", "width"):
            check(np.array_equal(ordinary[key], paired[key]), "both implicit systems share identical " + key)
        check(
            [exact(value) for value in ordinary["width"][i, select]] == width, "reference uses the actual wet volumes"
        )

        def vector(fields, name):
            return [exact(value) for value in fields[name][i, select]]

        rhs = vector(ordinary, "rhs")
        interface = vector(ordinary, "delta")
        coef = vector(ordinary, "coefficient")

        def independent(fields, clock, assembled):
            n = len(rhs)
            A = mp.matrix(n)
            if assembled:
                lower, upper, diag, bottom = (vector(fields, key) for key in ("lower", "upper", "diagonal", "bottom"))
                diag[0] = bottom[0]
            else:
                lower = [0] + [-interface[j - 1] / width[j] for j in range(1, n)]
                upper = [-interface[j] / width[j] for j in range(n - 1)] + [0]
                diag = [1 - a - c + clock * factor for a, c, factor in zip(lower, upper, coef, strict=True)]
            for j in range(n):
                A[j, j] = diag[j]
                if j:
                    A[j, j - 1] = lower[j]
                if j + 1 < n:
                    A[j, j + 1] = upper[j]
            return list(mp.lu_solve(A, mp.matrix(rhs)))

        def balance(ordinary_state, paired_state, ordinary_rates, paired_rates):
            return sum(
                mass * (tr * ro - (ep - eo) - dt * rp)
                for mass, eo, ep, ro, rp in zip(
                    water_mass, ordinary_state, paired_state, ordinary_rates, paired_rates, strict=True
                )
            )

        def stock_balance(a, b):
            return balance(
                a, b, [u * r for u, r in zip(a, coef, strict=True)], [u * r for u, r in zip(b, coef, strict=True)]
            )

        resolved = independent(ordinary, tr, False), independent(paired, dt, False)
        assembled = independent(ordinary, tr, True), independent(paired, dt, True)
        actual = vector(ordinary, "solution"), vector(paired, "solution")
        physical_error = stock_balance(*resolved)
        assembled_error = stock_balance(*assembled)
        solved_error = stock_balance(*actual)
        measured_error = balance(
            vector(saved, "ordinary"),
            vector(saved, "paired"),
            vector(saved, "ordinary_rate"),
            vector(saved, "active_rate"),
        )
        original_error = balance(
            vector(original, "ordinary"), vector(original, "paired"),
            vector(original, "ordinary_rate"), vector(original, "active_rate"),
        )
        check(abs(physical_error) <= mp.mpf(".01"), "independent extended-precision physical donor and receiver close")
        columns.append(
            dict(
                cell=[x, y],
                original_measured_J=float(original_error),
                exact_physical_J=float(physical_error),
                rounded_coefficients_J=float(assembled_error),
                implicit_storage_J=float(solved_error),
                measured_native_J=float(measured_error),
                coefficient_rounding_J=float(assembled_error - physical_error),
                solver_and_storage_rounding_J=float(solved_error - assembled_error),
                handling_and_rate_rounding_J=float(measured_error - solved_error),
            )
        )
        report["columns"] = columns
        save()
    check(
        abs(columns[0]["measured_native_J"]) > 0.01 and abs(columns[0]["original_measured_J"]) > 0.01,
        "both native executions fail the unchanged work limit",
    )
    report.update(
        status="verified",
        stage="complete",
        eddy_precision_cause_verified=True,
        original_signed_opening_accepted=False,
        scope="Saved-only exact reconstruction of the two physical eddy equations at the rejected signed opening. Both retained native executions miss the original work limit. The observer changed one ordinary stock entry and its rate at their rounding scales. Exact physical assembly, rounded assembly, native solve and final stock are compared without accepting the signed opening.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "native_steps", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
