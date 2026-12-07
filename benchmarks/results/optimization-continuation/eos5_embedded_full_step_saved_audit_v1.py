"""Consume the verified corrected physical products inside one ordinary Veros step."""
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
STEM = "eos5-embedded-full-step-saved-audit-v1"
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
    original_replay = json.loads(checked(SPEC["original_replay"]).read_text())
    runtime = json.loads(checked(SPEC["original_guard"]).read_text())
    failure = checked(SPEC["original_log"]).read_text()
    check(
        original_replay["native_steps"] == 1
        and runtime["status"] == "error"
        and "unsupported operand type(s) for -: 'float' and 'list'" in failure,
        "native replay completed before independent observer serialization failed",
    )
    check(
        all(row["passed"] for row in original_replay["checks"]),
        "all native routing, ownership and turbulence checks completed successfully",
    )

    def arrays(record):
        with np.load(checked(record), allow_pickle=False) as f:
            return {key: f[key] for key in f.files}

    stored = arrays(original_replay["boundaries"])
    stages = (
        "friction_open",
        "replaced_friction",
        "tracer_open",
        "tracer_close",
        "eddy_stock_comparison",
        "new_eddy_transfer",
        "TKE_open",
        "TKE_close",
    )
    captures = {
        stage: {k.removeprefix(stage + "_"): v for k, v in stored.items() if k.startswith(stage + "_")}
        for stage in stages
    }
    paired = json.loads(checked(SPEC["paired_boundary"]).read_text())
    candidate = json.loads(checked(SPEC["forced_pair"]).read_text())
    original = arrays(paired["boundaries"])
    endpoints = arrays(candidate["embedded_endpoints"])
    work = arrays(candidate["owner_work"])
    velocities = arrays(candidate["momentum_output"])
    inputs = [arrays(candidate[side + "_input"]) for side in ("west", "east")]
    corrected = [arrays(candidate[side + "_state"]) for side in ("west", "east")]
    owner_cells = [tuple(map(int, row)) for row in work["cells"]]
    with np.load(checked(SPEC["state"]), allow_pickle=False) as f:
        archive = {key: f[key] for key in ("maskW", "dzw", "area_t", "kbot")}
    settings = json.loads(checked(SPEC["historical"]).read_text())["response_settings"]
    pair = ((29, 5), (30, 5))
    faces = sorted(
        {(axis, a, b) for x, y in pair for axis, a, b in (("u", x - 1, y), ("u", x, y), ("v", x, y - 1), ("v", x, y))}
    )
    dt, tr, rho = (L(settings[k]) for k in ("dt_mom", "dt_tracer", "rho_0"))
    nominal_width = archive["dzw"].astype(L)
    nominal_width[-1] /= 2
    bor = [int(archive["kbot"][cell]) - 1 for cell in pair]
    report["native_trace"] = original_replay["boundaries"]
    report["stage"] = "independent retained native boundary verification"
    save()
    for stage, fields in (
        ("friction_open", ("velocity", "viscosity")),
        ("tracer_open", ("T", "S", "surface_T", "surface_S")),
    ):
        for name in fields:
            check(
                np.array_equal(captures[stage][name], original[f"{stage}_{name}"]),
                "the verified replacement uses the exact observed opening " + stage + "/" + name,
            )
    actual = captures["replaced_friction"]
    changed = captures["tracer_open"]["momentum"]
    ordinary = captures["friction_open"]["velocity"]
    for i, (axis, x, y) in enumerate(faces):
        key = f"{axis}-{x}-{y}"
        if key not in velocities:
            continue
        n = velocities[key].size
        check(
            np.array_equal(actual["velocity"][i, -n:], velocities[key]),
            "the native pressure solve receives the exact resolved face update",
        )
        u = ordinary[i, -n:].astype(L)
        v = actual["velocity"][i, -n:].astype(L)
        du = actual["tendency"][i, -n:].astype(L)
        check(
            np.max(abs(v - u - dt * du)) <= 500 * np.finfo(float).eps * np.max(abs(u) + abs(v)),
            "native pressure is given the corresponding friction tendency",
        )
    check(np.max(abs(changed - actual["velocity"])) > 1e-8, "the native pressure and other momentum terms are active")
    opening, ending = (captures[key] for key in ("TKE_open", "TKE_close"))
    eddies = captures["eddy_stock_comparison"]
    paired_result = []
    for i, (x, y) in enumerate(owner_cells):
        wet = archive["maskW"][x, y]
        width = nominal_width[wet]
        area = L(archive["area_t"][x, y])
        factor = rho * area
        weights = factor * width

        def work_integral(field):
            return dt * np.dot(weights, field[i, wet].astype(L))

        applied = work_integral(actual["credit"] - actual["native_credit"])
        should_be = dt * np.dot(
            weights, (work["native_replacement_rate"][i, wet] - work["old_native_rate"][i, wet]).astype(L)
        )
        check(abs(applied - should_be) <= L(".01"), "replacement friction credited to this owner exactly once")
        check(np.array_equal(opening["K_diss_v"][i], actual["credit"][i]), "the owner work survives later native terms")
        alpha = L(settings["AB_eps"])
        adv = tr * (
            (L("1.5") + alpha) * ending["advection"][i, wet].astype(L)
            - (L(".5") + alpha) * opening["prior_advection"][i, wet].astype(L)
        )
        external = work_integral(opening["K_diss_bot"] - opening["P_diss_adv"])
        external += factor * dt * (L(opening["forc_tke_surface"][i]) + L(ending["surface_correction"][i]))
        native_eddy = work_integral(opening["eke_diss_iw"] + opening["eke_diss_tke"])
        stock = np.dot(weights, ending["energy"][i, wet].astype(L) - opening["energy"][i, wet].astype(L))
        exchange = external + native_eddy + work_integral(opening["K_diss_v"]) - work_integral(ending["dissipation"])
        if (x, y) not in pair:
            exchange -= work_integral(opening["P_diss_v"] + opening["P_diss_nonlin"])
            check(
                abs(stock - exchange - np.dot(weights, adv)) <= L(".01"),
                "independent exterior native turbulence stock balance",
            )
            continue
        local = pair.index((x, y))
        input_state = inputs[local]
        reference = L(corrected[local]["work"])
        check(
            np.array_equal(opening["energy"][i, wet], input_state["energy"])
            and np.array_equal(opening["prior_advection"][i], original["TKE_open_prior_advection"][local])
            and np.array_equal(ending["advection"][i], original["TKE_close_advection"][local]),
            "the measured opening TKE and native explicit transport are retained exactly",
        )
        check(
            abs(stock - exchange + reference - np.dot(weights, adv)) <= L(".01"),
            "independent embedded turbulent stock with corrected work and native explicit transport",
        )
        check(
            np.all(ending["energy"][i, wet] > 0) and np.all(eddies["paired"][local, wet] >= 0),
            "the embedded pair keeps positive turbulence and nonnegative eddies",
        )
        desired = endpoints[f"column{local}_eddies"].astype(L)
        check(
            abs(np.dot(weights, eddies["paired"][local, wet].astype(L) - desired)) <= L(".01"),
            "the host EKE state contains one paired debit",
        )
        paired_result.append(
            dict(
                cell=[x, y],
                embedded_turbulence_balance_error_J=float(stock - exchange + reference - np.dot(weights, adv)),
            )
        )

    sys.path.insert(0, SPEC["mpmath_path"])
    import mpmath as mp
    from types import SimpleNamespace
    from eos5_column_reference_v2 import exact, functions, finite_energy

    mp.mp.dps = 80
    eos = functions(
        checked(SPEC["eos"]).read_text(), SimpleNamespace(asarray=lambda x: x, maximum=max, sqrt=mp.sqrt, log=mp.log)
    )
    for i, (x, y) in enumerate(pair):
        k = bor[i]
        area = archive["area_t"][x, y]
        old = inputs[i]
        p, h, w = (old[key] for key in ("pressure", "h", "width"))
        initial_tracers = [[exact(r) + exact(f) for r, f in zip(A, B)] for A, B in zip(old["high"], old["low"])]
        retained = [list(map(exact, captures["tracer_close"][key][i, k:])) for key in ("T", "S")]
        compensated = [
            [exact(r) + exact(f) for r, f in zip(A, B)]
            for A, B in zip(endpoints[f"column{i}_high"], endpoints[f"column{i}_low"])
        ]
        for j, key in enumerate(("T", "S")):
            inventory = sum(exact(v) * (b - a) for v, a, b in zip(h, initial_tracers[j], retained[j]))
            expected = exact(tr) * exact(old["surface_tracer_flux"][j])
            scale = max(mp.mpf(1), abs(sum(exact(v) * a for v, a in zip(h, initial_tracers[j]))))
            check(
                abs(inventory - expected) <= mp.mpf("1e-12") * scale,
                "original embedded tracer inventory with surface flux",
            )
        compensated_energy = finite_energy(*initial_tracers, *compensated, p, h, rho, area, eos)
        represented_energy = finite_energy(*initial_tracers, *retained, p, h, rho, area, eos)
        check(
            abs(compensated_energy - represented_energy) <= mp.mpf(str(SPEC["PE_recovery_bound_J"])),
            "ordinary tracer storage meets the original finite pressure energy bound",
        )
        density_work = mp.mpf(0)
        for j, kh in enumerate(corrected[i]["input_kh"][:-1]):
            pressure = exact(p[j])
            dn = 0
            for T, S in (initial_tracers, retained):
                dn += eos["gsw_rho"](S[j + 1], T[j + 1], pressure) - eos["gsw_rho"](S[j], T[j], pressure)
            N = -exact(settings["grav"]) / (2 * exact(rho) * exact(old["d"][j])) * dn
            density_work += exact(rho) * exact(area) * exact(tr) * exact(kh) * N * exact(w[j])
        mismatch = abs(density_work - exact(corrected[i]["work"]))
        paired_result[i]["represented_work_error_J"] = float(mismatch)
        report["embedded_columns"] = paired_result
        save()
        check(mismatch <= mp.mpf(".01"), "original independent work precision after ordinary tracer storage")
    report.update(
        status="verified",
        stage="complete",
        one_captured_boundary_embedded_step_verified=True,
        candidate_steps=0,
        reused_native_steps=1,
        scope="One native step from the identical captured opening with fixed precomputed physical products. The native stages consume the precisely matched payload and retain pressure, transport and exterior work. Live generation on the next opening remains separate.",
    )

except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "embedded_columns", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
