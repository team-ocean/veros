"""Check the eddy work shared by the two native clocks at a retained step boundary."""
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-native-exchange-v1"
SP = B / (STEM + "-specification.json")
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
start = time.perf_counter()
L = np.longdouble
report = dict(status="running", checks=[], native_steps=0, candidate_steps=0)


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
    for item in SPEC["sources"]:
        checked(item)
    ir = json.loads(checked(SPEC["boundary"]).read_text())
    check(ir["native_insertion_boundaries_verified"] and ir["native_steps"] == 1, "same admitted ordinary boundaries")
    with np.load(checked(ir["boundaries"]), allow_pickle=False) as z:
        native = {key: z[key] for key in z.files}
    with np.load(checked(SPEC["state"]), allow_pickle=False) as z:
        old = {key: z[key] for key in ("area_t", "zt", "dzt", "dzw", "kbot", "maskW", "eke", "tau")}
    settings = json.loads(checked(SPEC["historical"]).read_text())["response_settings"]
    dt, tr, rho = (L(settings[key]) for key in ("dt_mom", "dt_tracer", "rho_0"))
    check(
        dt > 0 and tr > dt and settings["enable_eke"] and not settings["enable_idemix"],
        "same unequal clocks and direct interior eddy transfer",
    )
    sys.path.insert(0, SPEC["mpmath_path"])
    import mpmath as mp
    import types
    from eos5_column_reference_v2 import exact, functions

    mp.mp.dps = 80
    F = functions(
        checked(SPEC["eos"]).read_text(),
        types.SimpleNamespace(maximum=max, sqrt=mp.sqrt, log=mp.log, asarray=lambda x: x),
    )
    width = old["dzw"].astype(L)
    width[-1] /= 2
    rows = []
    fields = {}
    for i, (x, y) in enumerate(((29, 5), (30, 5))):
        k = int(old["kbot"][x, y]) - 1
        active = old["maskW"][x, y]
        check(k >= 0 and not np.any(active[:k]) and np.all(active[k:]), "same complete wet turbulence column")
        volume = rho * L(old["area_t"][x, y]) * width[k:]
        source = (native["new_eddy_transfer_iw"][i, k:] + native["new_eddy_transfer_tke"][i, k:]).astype(L)
        check(np.all(source >= 0) and np.any(source > 0), "strictly positive native eddy loss in this column")
        stock = old["eke"][x, y, k:, int(old["tau"])].astype(L)
        debit = tr * source
        credit = dt * source
        excess = debit - credit
        finite = np.minimum(stock, credit)
        check(
            np.all(stock >= 0) and np.all(credit <= stock), "actual opening finite donor covers the native TKE credit"
        )
        check(
            abs(
                np.dot(volume, credit)
                - L(ir["columns"][i]["named_turbulence_sources_J"]["eke_diss_iw"])
                - L(ir["columns"][i]["named_turbulence_sources_J"]["eke_diss_tke"])
            )
            <= L(".01"),
            "the independent turbulence credit matches the ordinary-step energy ledger",
        )
        paired_gap = np.dot(volume, excess)
        check(
            paired_gap > L(".01") and np.dot(volume, credit) > 0,
            "the unmodified two clocks do not close a paired transfer",
        )
        check(
            abs(np.dot(volume, debit) - tr / dt * np.dot(volume, credit)) <= L(".01"),
            "the mismatch follows the two native clocks",
        )
        signed = (-native["TKE_open_P_diss_adv"][i, k:] + native["TKE_open_K_diss_bot"][i, k:]).astype(L)
        surface = L(native["TKE_open_forc_tke_surface"][i]) / width[-1]
        nonvertical = source + signed
        nonvertical[-1] += surface
        # Surface wind work is attached to the top W-cell volume.
        before = native["TKE_open_energy"][i, k:].astype(L)
        grav, rho0 = (exact(settings[key]) for key in ("grav", "rho_0"))
        t, s = (native["tracer_open_" + key][i, k:] for key in ("T", "S"))
        n = []
        for j in range(len(t) - 1):
            p = abs(exact(old["zt"][k + j]))
            top = F["gsw_rho"](exact(s[j + 1]), exact(t[j + 1]), p)
            bottom = F["gsw_rho"](exact(s[j]), exact(t[j]), p)
            n.append(-grav / rho0 * (top - bottom) / exact(old["dzw"][k + j]))
        n.append(n[-1])
        N = np.asarray(n, dtype=float)
        check(
            np.all(before > 0) and np.all(np.isfinite(N)),
            "finite positive turbulent stock and independent pressure-dependent density",
        )
        eligibility = bool(np.all(6.6 * N > 1e-11))
        if eligibility:
            length = np.sqrt(2.0) * np.sqrt(before) / np.sqrt(N)
            raw = L(settings["c_k"]) * length * np.sqrt(before)
            eligibility = bool(
                np.all(length > settings["mxl_min"])
                and np.max(length) < np.min(old["dzt"][k:])
                and np.max(raw) < settings["kappaM_max"]
            )
        fields.update(
            {
                f"column{i}_" + name: value
                for name, value in (
                    ("stratification", N),
                    ("turbulence", before),
                    ("eddy_debit", debit),
                    ("eddy_credit", credit),
                    ("eddy_finite_debit", finite),
                    ("other_sources", nonvertical),
                )
            }
        )
        rows.append(
            dict(
                cell=[x, y],
                native_eddy_debit_J=float(np.dot(volume, debit)),
                native_TKE_credit_J=float(np.dot(volume, credit)),
                unmatched_paired_stock_J=float(paired_gap),
                credit_to_debit_ratio=float(dt / tr),
                minimum_prevertical_N_squared=float(np.min(N)),
                free_mixing_length_domain=eligibility,
                retained_nonvertical_source_has_sink=bool(np.any(nonvertical < 0)),
                negative_retained_source_layers=int(np.count_nonzero(nonvertical < 0)),
            )
        )
    path = OUT / "native-exchange-and-support.npz"
    np.savez_compressed(path, **fields)
    report.update(
        status="verified",
        native_exchange_discriminator_verified=True,
        columns=rows,
        profiles=ref(path),
        scope="Saved rate and geometry analysis of one ordinary step. No source, clock, or physical update was changed.",
    )
except Exception:
    import traceback

    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "columns", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
