"""Resolve the observation budget using only four admitted coarse eastern roots."""
from pathlib import Path
import hashlib
import json
import sys
import time
import traceback

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-shared-pair-observation-bound-v3"
SP = B / (STEM + "-specification.json")
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
start = time.perf_counter()
report = dict(status="running", checks=[], roots=0, time_integrations=0, witnesses={})


def ref(path):
    p = Path(path)
    with p.open("rb") as f:
        return dict(path=str(p), sha256=hashlib.file_digest(f, "sha256").hexdigest())


def checked(info):
    p = Path(info["path"])
    assert ref(p) == info
    return p


def load(info):
    return json.loads(checked(info).read_text())


def arrays(info):
    with np.load(checked(info), allow_pickle=False) as z:
        return dict(z)


def save():
    report["seconds"] = time.perf_counter() - start
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(value, name):
    report["checks"].append(dict(name=name, passed=bool(value)))
    save()
    assert value, name


try:
    checked(SPEC["producer"])
    for src in SPEC["sources"]:
        checked(src)
    sys.path.insert(0, SPEC["mpmath_path"])
    import mpmath as mp
    from eos5_pair_observation_v1 import (
        endpoints,
        face_loss,
        hull_error,
        mixing_witnesses,
        thermodynamics,
    )

    eos = thermodynamics(checked(SPEC["EOS_source"]).read_text())
    limit = mp.mpf(SPEC["work_limit_J"])
    decision = load(SPEC["parent"])
    first = load(SPEC["entry"])
    second = load(SPEC["carry"])
    check(first["paired_entry_verified"] and second["two_corrected_intervals_verified"], "admitted two-interval roots")
    settings = load(SPEC["historical_settings"])["response_settings"]
    with np.load(checked(SPEC["archive"]), allow_pickle=False) as z:
        i, j = 30, 5
        k = int(z["kbot"][i, j]) - 1
        tau = int(z["tau"])
        depth, spacing = z["dzt"], z["dzw"]
        width = spacing[k:].copy()
        width[-1] /= 2
        geometry = dict(
            rho=settings["rho_0"],
            gravity=settings["grav"],
            area=float(z["area_t"][i, j]),
            dt_mom=900.0,
            dt_tracer=43200.0,
            h=depth[k:],
            d=spacing[k:],
            pressure=np.abs(z["zt"][k:]),
            width=width,
        )
        high = np.stack([z[name][i, j, k:, tau] for name in ("temp", "salt")])
        base = dict(high=high, low=np.zeros_like(high), energy=z["tke"][i, j, k:, tau], EKE=z["eke"][i, j, k:, tau])
        faces = {}
        for axis, x, y in (("u", i - 1, j), ("u", i, j), ("v", i, j - 1), ("v", i, j)):
            wet = z["mask" + axis.upper()][x, y]
            if not np.any(wet):
                continue
            bottom = int(np.argmax(wet))
            key = f"{axis}-{x}-{y}"
            faces[key] = (z[axis][x, y, bottom:, tau], depth[bottom:], float(z["area_" + axis][x, y]))
    check(len(faces) == 3, "three wet eastern faces including the shared interface")

    accumulated = {}
    for beta in ("0.0", "0.001"):
        initial = base
        previous = {name: fields[0] for name, fields in faces.items()}
        total = mp.iv.mpf(0)
        for step, r in enumerate((first, second), 1):
            case = r["cases"][beta]
            ledger = case["phases"]["corrected"][1]
            out = arrays(ledger["accepted"])
            final = arrays(ledger["endpoint"])
            velocities = arrays(case["velocities"]["full" if step == 1 else "corrected"])
            loss = (
                sum(
                    face_loss(previous[name], velocities[name], h, area, geometry["rho"])
                    for name, (_, h, area) in faces.items()
                )
                / 2
            )
            check(hull_error(loss, ledger["friction_credit_J"]) <= limit, "independent face kinetic credit")
            witnesses, enthalpy = mixing_witnesses(eos, geometry, initial, final, out, ledger, loss)
            check(
                hull_error(enthalpy, ledger["finite_enthalpy_change_J"]) <= limit,
                "analytic pressure change agrees with archived independent pressure integration",
            )
            errors = {key: hull_error(w, ledger["mixing_work_J"]) for key, w in witnesses.items()}
            check(
                all(v <= limit for v in errors.values()), "all root work witnesses resolved at existing work precision"
            )
            widths = {key: endpoints(w)[1] - endpoints(w)[0] for key, w in witnesses.items()}
            check(
                all(widths[k] < mp.mpf("1e-15") for k in ("density", "turbulence")) and widths["pressure"] <= limit,
                "arithmetic is resolved and pressure encloses stored conversion rounding",
            )
            report["witnesses"][f"{beta}/{step}"] = dict(
                errors_J={k: str(v) for k, v in errors.items()},
                intervals_J={k: list(map(str, endpoints(w))) for k, w in witnesses.items()},
                independent_PE_disagreement_J=str(hull_error(enthalpy, ledger["finite_enthalpy_change_J"])),
            )
            total += witnesses["density"]
            initial = final
            previous = velocities
            save()
        accumulated[beta] = total
    effect = accumulated["0.001"] - accumulated["0.0"]
    budget = mp.mpf(str(decision["matched_time_preflight"]["two_interval_one_percent_of_coarse_effect_J"]))
    bound = 12 * limit
    check(
        hull_error(effect, decision["matched_time_preflight"]["actual_coarse_positive_east_accumulated_J"]) <= 4 * limit
        and bound < budget,
        "prospective paired comparison has room for the time-discretization difference",
    )
    report.update(
        status="verified",
        observation_bound_verified=True,
        combined_work_allowance_J=str(bound),
        coarse_effect_interval_J=list(map(str, endpoints(effect))),
        one_percent_budget_J=str(budget),
        scope="All four realised coarse eastern roots meet the independent observer bound. The same mandatory per-root witness applies to every fine root. It bounds the recovered response of admitted discrete trajectories, including pressure and turbulent budgets. It does not modify the original one-interval allowances or certify unseen states.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(
    json.dumps(
        {k: report.get(k) for k in ("status", "observation_bound_verified", "combined_work_allowance_J", "error")}
    )
)
if report["status"] != "verified":
    raise SystemExit(1)
