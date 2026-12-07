"""Measure pressure work after rounding the corrected surface flux."""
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
STEM = "eos5-embedded-common-small-negative-second-restoring-v1"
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
    from types import SimpleNamespace

    sys.path.insert(0, SPEC["mpmath_path"])
    import mpmath as mp
    from eos5_column_reference_v2 import exact, functions, finite_energy

    mp.mp.dps = 80
    eos = functions(
        checked(SPEC["eos"]).read_text(),
        SimpleNamespace(asarray=lambda x: x, maximum=max, sqrt=mp.sqrt, log=mp.log),
    )
    for source in SPEC["sources"]:
        checked(source)
    parent = json.loads(checked(SPEC["transport_decision"]).read_text())
    feedback = json.loads(checked(SPEC["feedback"]).read_text())
    native = json.loads(checked(SPEC["sources_result"]).read_text())
    check(
        feedback["feedback_screen_verified"]
        and feedback["needs_native_feedback"]
        and native["compensated_second_signed_eddy_verified"],
        "use the measured second opening and independent amplified feedback",
    )
    with np.load(checked(parent["accepted_state"]), allow_pickle=False) as f:
        state = dict(f)
    with np.load(checked(parent["next_opening"]), allow_pickle=False) as f:
        cells = ((29, 5), (30, 5))
        opening = {
            key: np.stack([f["prevertical_" + key][:, x, y] for x, y in cells], axis=1)
            for key in ("high", "low")
        }
        opening["surface"] = np.stack((f["source_temp"], f["source_salt"]))
    with np.load(checked(feedback["amplified_differences"]), allow_pickle=False) as f:
        differences = dict(f)
    meta = json.loads(checked(SPEC["historical"]).read_text())
    dt = exact(meta["response_settings"]["dt_tracer"])
    rho = exact(meta["response_settings"]["rho_0"])
    month = 30 * 86400
    phase = exact(state["time"]) % (12 * month)
    index = int(mp.floor(phase / month))
    fraction = (phase - index * month) / month
    tau = int(state["tau"])

    corrected = []
    for i, (x, y) in enumerate(((29, 5), (30, 5))):
        mask = state["maskT"][x, y]
        pressure = abs(state["zt"][mask])
        widths = state["dzt"][mask]
        high = [list(map(exact, item[i, mask])) for item in opening["high"]]
        low = [list(map(exact, item[i, mask])) for item in opening["low"]]
        represented = [[a + b for a, b in zip(H, L, strict=True)] for H, L in zip(high, low, strict=True)]

        def period(key):
            vals = state[key][x, y]
            return (1 - fraction) * exact(vals[index]) + fraction * exact(vals[(index + 1) % 12])

        area = exact(state["area_t"][x, y])
        T, S = (exact(state[name][x, y, -1, tau]) for name in ("temp", "salt"))
        dT, dS = (exact(state[name][x, y, -1, tau]) for name in ("temp_low", "salt_low"))
        cp = exact(3991.86795711963)
        dqT = -period("qnec") * dT / (cp * rho)
        dqS = -exact(widths[-1]) * dS / month
        check(
            all(T + sign * max(SPEC["radii"]) * dT >= exact(-1.8) for sign in (-1, 1)),
            "the amplified and represented temperatures stay on the same ice-free forcing branch",
        )

        def surface_energy(flux):
            endpoint = [list(item) for item in represented]
            for j, value in enumerate(flux):
                endpoint[j][-1] += dt * value / exact(widths[-1])
            return finite_energy(*represented, *endpoint, pressure, widths, rho, area, eos)

        analytic = (dqT, dqS)
        target = surface_energy(analytic)
        for radius in SPEC["radii"]:
            observed = [exact(differences[f"{radius}_tracer_open_surface_{key}"][i]) for key in ("T", "S")]
            check(
                abs(surface_energy(observed) - target) <= mp.mpf(".01"),
                "analytic surface restoring agrees with independent native finite differences",
            )
        baseline = list(map(exact, opening["surface"][:, i]))
        total = [a + b for a, b in zip(baseline, analytic, strict=True)]
        stored = list(map(float, total))
        effective = [exact(value) - old for value, old in zip(stored, baseline, strict=True)]
        loss = abs(surface_energy(effective) - target)
        corrected.append(
            dict(
                cell=[x, y],
                native_surface=list(map(float, baseline)),
                analytic_offsets=list(map(float, analytic)),
                binary64_surface=stored,
                uncorrected_pressure_error_J=float(abs(target)),
                rounding_pressure_error_J=float(loss),
                represented=bool(loss <= mp.mpf(".01")),
            )
        )
        report["columns"] = corrected
        save()
    material_surface = {
        effect for effect in feedback["significant_effects"] if effect.endswith("surface tracer pressure feedback")
    }
    computed = {
        f"{x},{y} surface tracer pressure feedback"
        for row in corrected for x, y in [row["cell"]] if row["uncorrected_pressure_error_J"] > .01
    }
    check(computed == material_surface, "the original work floor identifies the same material restoring effects")
    report.update(
        status="verified",
        stage="complete",
        rounding_discriminator_verified=True,
        usable_existing_surface_input=all(row["represented"] for row in corrected),
        scope="Saved-data validation of the two-part surface restoring correction for the presently admitted opening. Analytic changes are checked against native amplified forecasts. Whether a single binary64 flux preserves the compensated work is measured separately. Momentum feedback remains outside this test.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "embedded_columns", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
