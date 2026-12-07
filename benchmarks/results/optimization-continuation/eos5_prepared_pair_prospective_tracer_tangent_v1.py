"""Compare the reusable tracer derivative with the independent carried variation."""
from pathlib import Path
import ast
import hashlib
import json
import os
import sys
import time
import traceback

import numpy as np

os.environ["JAX_PLATFORMS"] = "cpu"
B = Path(__file__).resolve().parent
STEM = "eos5-prepared-pair-prospective-tracer-tangent-v1"
SP = B / (STEM + "-specification.json")
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
L = np.longdouble
report = dict(status="running", stage="admission", checks=[], physical_roots=0, momentum_stages=0)
start = time.perf_counter()


def ref(p):
    p = Path(p)
    with p.open("rb") as f:
        return dict(path=str(p), sha256=hashlib.file_digest(f, "sha256").hexdigest())


def checked(v):
    p = Path(v["path"])
    assert ref(p) == v, p
    return p


def load(v):
    return json.loads(checked(v).read_text())


def arrays(v):
    with np.load(checked(v), allow_pickle=False) as z:
        return dict(z)


def save():
    report["seconds"] = time.perf_counter() - start
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(value, name):
    report["checks"].append(dict(name=name, passed=bool(value)))
    save()
    assert value, name


label = "common"


def snapshot(name, fields):
    path = OUT / f"{label}-{name}.npz"
    np.savez_compressed(path, **fields)
    return ref(path)


def same(actual, expected):
    return np.allclose(actual, expected, rtol=1e-11, atol=1e-16)


try:
    checked(SPEC["producer"])
    for path in SPEC["sources"]:
        checked(path)
    cfg = checked(SPEC["configuration"])
    fn = next(
        node
        for node in ast.parse(cfg.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "configure"
    )
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(cfg), "exec"), globals())
    sys.path.insert(0, SPEC["worktree"])
    configure("cpu")
    from types import SimpleNamespace
    from benchmarks.ad_demos.prepared_pair import solve_tracer_tangent

    independent = load(SPEC["tangent"])
    first = load(SPEC["opening"])
    work = load(SPEC["work_tangent"])
    signed = load(SPEC["signed_replay"])
    check(
        independent["two_positive_corrected_interval_tangent_verified"]
        and work["split_forecast_work_tangent_verified"]
        and signed["verified"],
        "same admitted independent reference and reusable signed path",
    )
    column = independent["columns"][1]
    seed = first["first_interval_carry"]["columns"][1]
    check(column["side"] == seed["side"] == "east", "actual eastern receiver in the second interval")
    incoming = arrays(seed["carry"])
    source = arrays(work["mechanical_carry"])["east_phase_rate_tangent"]
    host = arrays(column["inputs"])
    archived_root = arrays(column["corrected_root"])
    expected = arrays(column["outputs"])
    report["stage"] = "reusable implicit tangent"
    save()
    with np.load(checked(SPEC["archive"]), allow_pickle=False) as z:
        area = float(z["area_t"][30, 5])
    result = solve_tracer_tangent(
        SimpleNamespace(area=area),
        dict(inputs=host, output=archived_root),
        high=np.stack((incoming["T"], incoming["S"])),
        low=np.zeros_like(host["low"]),
        energy=incoming["energy"],
        preceding_shear=incoming["preceding_shear"],
        source_schedule=source,
    )
    work_difference = L(result["work"]) - L(expected["work"]) + L(column["independent_work_slope_error_J"])
    check(abs(work_difference) <= L(".01"), "original independent work variation precision")
    check(np.max(abs(result["residual"])) <= 1e-13, "original differentiated residual bound")
    observables = (
        "end",
        "mean",
        "mean_mu",
        "mean_kh",
        "heat",
        "N",
        "Nold",
        "Nnew",
        "Q",
        "work",
        "cn_delta",
        "cn_high",
        "cn_low",
        "input_mu",
        "input_kh",
        "phase_fractions",
        "incoming_energy",
    )
    for metric in observables:
        check(same(result[metric], expected[metric]), "independent inherited tracer variation " + metric)
    dt, tr = L(host["dt_mom"]), L(host["dt_tracer"])
    cn = archived_root
    normalized = tuple(v.astype(L) for v in (result["end"], incoming["energy"], dt * np.mean(source, axis=0)))
    ending, opening, credit = normalized
    directed_transport = dt * (
        result["Q"].astype(L) @ cn["mean"].astype(L) + cn["Q"].astype(L) @ result["mean"].astype(L)
    )
    directed_mixing = tr * (
        result["input_kh"].astype(L) * cn["N"].astype(L) + cn["input_kh"].astype(L) * result["N"].astype(L)
    )
    directed_heat = dt * result["heat"].astype(L)
    terms = ending, -opening, -credit, -directed_transport, directed_mixing, directed_heat
    check(
        np.max(abs(sum(terms))) <= 500 * np.finfo(float).eps * np.max(sum(map(abs, terms))),
        "original independent differentiated energy bank",
    )
    report["tangent"] = snapshot("east-corrected-tangent", result)
    report.update(
        status="verified",
        stage="complete",
        reusable_tracer_tangent_verified=True,
        side="east",
        window=2,
        new_roots=0,
        full_column_tangent_calls=1,
        independent_work_error_J=float(work_difference),
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "new_roots", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
