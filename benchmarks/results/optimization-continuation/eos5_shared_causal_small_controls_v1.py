"""Test the corrected response at the two original smaller signed turbulence controls."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
import traceback

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-shared-causal-small-controls-v1"
SP = B / (STEM + "-specification.json")
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
L = np.longdouble
report = dict(status="running", checks=[], cases={}, native_stages=0, physical_roots=0)
started = time.perf_counter()


def ref(q):
    q = Path(q)
    return dict(path=str(q), sha256=hashlib.sha256(q.read_bytes()).hexdigest())


def checked(v):
    assert ref(v["path"]) == v, v["path"]
    return Path(v["path"])


def load(v):
    return json.loads(checked(v).read_text())


def save():
    report["seconds"] = time.perf_counter() - started
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(condition, name):
    report["checks"].append(dict(name=name, passed=bool(condition)))
    save()
    assert condition, name


def invoke(kind, label, settings, base):
    path = OUT / f"{label}-{kind}-specification.json"
    destination = OUT / f"{label}-{kind}"
    worker = checked(SPEC["workers"][kind])
    child = dict(base, producer=ref(worker), out=str(destination), dt_mom=SPEC["dt_mom"], dt_tracer=SPEC["dt_tracer"])
    child.update(settings)
    path.write_text(json.dumps(child, indent=2) + "\n")
    log = OUT / f"{label}-{kind}.log"
    report.update(stage=kind, case_label=label)
    save()
    with log.open("w") as f:
        status = subprocess.run([sys.executable, str(worker), str(path)], stdout=f, stderr=subprocess.STDOUT)
    result = destination / "result.json"
    entry = dict(returncode=status.returncode, specification=ref(path), log=ref(log))
    if result.exists():
        entry["result"] = ref(result)
    report["cases"][report["beta"]]["runs"].append(entry)
    check(status.returncode == 0, f"{label} {kind} passed original physical checks")
    return json.loads(result.read_text()), ref(result)


def arrays(v):
    with np.load(checked(v), allow_pickle=False) as z:
        return dict(z)


try:
    checked(SPEC["producer"])
    for dep in SPEC["workers"].values():
        checked(dep)
    face_spec = load(SPEC["momentum_specification"])
    mix_spec = load(SPEC["mixing_specification"])
    root_spec = dict(load(SPEC["root_specification"]), baseline_tangent=SPEC["baseline_tangent"])
    baseline, tangent = load(SPEC["baseline_tangent"]), load(SPEC["parent"])
    check(
        baseline["bilateral_scheduled_mixing_tangent_verified"]
        and tangent["status"] == "corrected_bilateral_tangent_and_original_larger_controls_verified",
        "independently verified corrected slope and original larger trials",
    )
    small = {}
    for beta in (0.0003, -0.0003):
        key = str(beta)
        report["beta"] = key
        case = dict(runs=[])
        report["cases"][key] = case
        early, early_ref = invoke("momentum", key + "-early", dict(beta=beta), face_spec)
        prediction, prediction_ref = invoke("mixing", key + "-early", dict(measured_work=early_ref), mix_spec)
        mid, mid_ref = invoke(
            "momentum",
            key + "-midpoint",
            dict(beta=beta, previous_stage=early_ref, previous_root=prediction_ref),
            face_spec,
        )
        full, full_ref = invoke(
            "corrected",
            key + "-full",
            dict(beta=beta, predictor_initial=early_ref, predictor_midpoint=mid_ref, dt_mom=900.0, dt_tracer=43200.0),
            face_spec,
        )
        scheduled, schedule_ref = invoke(
            "scheduled",
            key + "-full",
            dict(beta=beta, full_momentum=full_ref, causal_first_half=early_ref, dt_mom=900.0, dt_tracer=43200.0),
            root_spec,
        )
        report["native_stages"] += sum(x["native_friction_stage_calls"] for x in (early, mid, full))
        report["physical_roots"] += prediction["physical_roots"] + scheduled["physical_roots"]
        check(
            all(x["shared_face_work_verified"] for x in (early, mid, full))
            and prediction["shared_face_mixing_verified"]
            and scheduled["bilateral_scheduled_energy_verified"],
            "physical predictor, all retained root checks and combined energy at " + key,
        )
        case["corrected"] = schedule_ref
        case["combined_energy"] = scheduled["combined_energy"]
        small[beta] = scheduled["cases"]
        save()
    report["stage"] = "original finite prediction"
    report["prediction"] = {}
    eps = L(np.finfo(float).eps)
    for item in baseline["columns"]:
        side = item["side"]
        direction = arrays(item["outputs"])
        actual = {beta: arrays(trial[side]["physical"]["accepted"]) for beta, trial in small.items()}
        finite = {}
        for field in ("end", "mean", "mean_mu", "mean_kh", "heat", "work", "N", "cn_delta"):
            centered = (actual[0.0003][field].astype(L) - actual[-0.0003][field].astype(L)) / (2 * L(0.0003))
            expected = direction[field]
            error, limit = float(np.max(abs(centered - expected))), 1e-8 + 0.002 * float(np.max(abs(expected)))
            check(error <= limit, "original smaller centered " + side + "/" + field)
            finite[field] = dict(error=error, limit=limit)
        base = L(SPEC["baseline_work_J"][side])
        slope = L(direction["work"])
        signed = {}
        for sign in (1, -1):
            beta = sign * 0.0003
            effect = L(actual[beta]["work"]) - base
            predicted = L(beta) * slope
            remainder = abs(effect - predicted)
            large = L(tangent["controls"][side]["signed_large"][str(sign * 0.001)]["remainder_J"])
            check(min(remainder, large) > 500 * eps * abs(base), "resolved retained Taylor remainders " + side)
            order = float(np.log(large / remainder) / np.log(L(0.001) / L(0.0003)))
            error = abs(effect - predicted) / abs(predicted)
            check(order >= 1.8 and error <= L(".1"), "original Taylor and useful finite prediction " + side)
            signed[str(beta)] = dict(
                effect_J=float(effect),
                prediction_J=float(predicted),
                relative_error=float(error),
                Taylor_order=order,
                remainders_J=[float(large), float(remainder)],
            )
        report["prediction"][side] = dict(centered=finite, signed=signed)
    check(report["native_stages"] == 6 and report["physical_roots"] == 8, "original bounded smaller controls")
    report.update(
        status="verified",
        stage="complete",
        original_bilateral_finite_controls_verified=True,
        scope="Full physical causal prediction in the prescribed fixed-exterior pair. Both signs at both original radii retain the Taylor and useful prediction criteria.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "beta", "native_stages", "physical_roots", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
