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
STEM = "eos5-embedded-storage-discriminator-v2"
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
    failed = json.loads(checked(SPEC["failed_storage_audit"]).read_text())
    check(
        failed["status"] == "failed"
        and not failed["checks"][-1]["passed"]
        and failed["checks"][-1]["name"] == "ordinary tracer storage meets the original finite pressure energy bound",
        "preserve the observed native storage failure",
    )
    report["stage"] = "compare one-part and two-part physical storage"
    sys.path.insert(0, SPEC["mpmath_path"])
    import mpmath as mp
    from types import SimpleNamespace
    from eos5_column_reference_v2 import exact, functions, finite_energy

    mp.mp.dps = 80
    eos = functions(
        checked(SPEC["eos"]).read_text(), SimpleNamespace(asarray=lambda x: x, maximum=max, sqrt=mp.sqrt, log=mp.log)
    )
    rows = []
    for i, (x, y) in enumerate(pair):
        k = bor[i]
        area = archive["area_t"][x, y]
        old = inputs[i]
        p, h, w = (old[key] for key in ("pressure", "h", "width"))
        starting = [[exact(r) + exact(f) for r, f in zip(A, B)] for A, B in zip(old["high"], old["low"])]
        ordinary = [list(map(exact, captures["tracer_close"][key][i, k:])) for key in ("T", "S")]
        high, low = (endpoints[f"column{i}_{part}"] for part in ("high", "low"))
        check(
            np.array_equal(np.stack([captures["tracer_close"][key][i, k:] for key in ("T", "S")]), high),
            "the host binary64 arrays retain the high part exactly",
        )
        recovered = [[a + exact(q) for a, q in zip(row, offset)] for row, offset in zip(ordinary, low, strict=True)]
        verified = [[exact(a) + exact(b) for a, b in zip(A, B)] for A, B in zip(high, low)]
        check(recovered == verified, "preserving the low part reconstructs the exact verified tracer state")
        context = (p, h, rho, area, eos)
        intended = finite_energy(*starting, *verified, *context)
        observed = {}
        for label, endpoint in (("ordinary", ordinary), ("with_compensation", recovered)):
            actual = finite_energy(*starting, *endpoint, *context)
            density = mp.mpf(0)
            for j, kh in enumerate(corrected[i]["input_kh"][:-1]):
                pressure = exact(p[j])
                jump = 0
                for T, S in (starting, endpoint):
                    jump += eos["gsw_rho"](S[j + 1], T[j + 1], pressure) - eos["gsw_rho"](S[j], T[j], pressure)
                N = -exact(settings["grav"]) / (2 * exact(rho) * exact(old["d"][j])) * jump
                density += exact(rho) * exact(area) * exact(tr) * exact(kh) * N * exact(w[j])
            inventory = []
            for j in range(2):
                residual = sum(exact(v) * (b - a) for v, a, b in zip(h, starting[j], endpoint[j]))
                residual -= exact(tr) * exact(old["surface_tracer_flux"][j])
                scale = max(mp.mpf(1), abs(sum(exact(v) * a for v, a in zip(h, starting[j]))))
                inventory.append(bool(abs(residual) <= mp.mpf("1e-12") * scale))
            observed[label] = dict(
                pressure_error_J=float(abs(intended - actual)),
                pressure_passed=bool(abs(intended - actual) <= mp.mpf(str(SPEC["PE_recovery_bound_J"]))),
                work_error_J=float(abs(density - exact(corrected[i]["work"]))),
                work_passed=bool(abs(density - exact(corrected[i]["work"])) <= mp.mpf(".01")),
                tracer_inventory_passed=all(inventory),
            )
        check(
            all(
                observed["with_compensation"][key]
                for key in (
                    "pressure_passed",
                    "work_passed",
                    "tracer_inventory_passed",
                )
            ),
            "original pressure, work and inventory limits with two-part storage",
        )
        rows.append(dict(cell=[x, y], **observed))
        report["columns"] = rows
        save()
    check(
        any(not x["ordinary"]["pressure_passed"] for x in rows),
        "the ordinary single-part storage physically fails the retained pressure-energy criterion",
    )
    report.update(
        status="verified",
        stage="complete",
        original_embedded_step_passed=False,
        storage_cause_verified=True,
        native_steps=0,
        candidate_steps=0,
        scope="The physical state was retained from the first embedded replay. Reattaching the exact omitted low part rescues the independent observers. It does not change the failed live trajectory or yet propagate both parts through native dynamics.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "embedded_columns", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
