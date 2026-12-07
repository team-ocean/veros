"""Verify the causal timing method on the previously untested negative sign."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
import traceback

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-shared-face-causal-negative-time-v1"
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


try:
    checked(SPEC["producer"])
    for dep in SPEC["workers"].values():
        checked(dep)
    face_base = load(SPEC["momentum_specification"])
    mix_base = load(SPEC["mixing_specification"])
    budget = load(SPEC["retained_baseline"])
    pos = load(SPEC["earlier_causal_result"])
    correction = load(SPEC["correction_specification"])
    signed = load(SPEC["original_signed_points"])
    check(
        pos["causal_work_timing_response_passed"] and signed["eastern_mixing_response_verified"],
        "verified causal positive and original signed full-step roots",
    )
    report["beta"] = "-0.001"
    case = dict(runs=[], half_steps=[])
    report["cases"]["-0.001"] = case
    prev_stage = None
    prev_root = None
    for half in (1, 2):
        settings = dict(beta=-0.001)
        if prev_stage is not None:
            settings.update(previous_stage=prev_stage, previous_root=prev_root)
        face, prev_stage = invoke("momentum", f"negative-half-{half}", settings, face_base)
        step, prev_root = invoke("mixing", f"negative-half-{half}", dict(measured_work=prev_stage), mix_base)
        report["native_stages"] += face["native_friction_stage_calls"]
        report["physical_roots"] += step["physical_roots"]
        case["half_steps"].append(next(c["physical"] for c in step["columns"] if c["index"] == [30, 5]))
        check(
            face["shared_face_work_verified"] and step["shared_face_mixing_verified"],
            "original physical gates for the negative reference",
        )
    keys = (
        "mixing_work_J",
        "dissipation_J",
        "friction_credit_J",
        "finite_enthalpy_change_J",
        "nonlinear_pressure_conversion_J",
        "physical_TKE_final_J",
    )
    fine = {
        key: (
            L(case["half_steps"][-1][key])
            if key == "physical_TKE_final_J"
            else sum(L(x[key]) for x in case["half_steps"])
        )
        for key in keys
    }
    original = next(x["physical"] for x in signed["cases"] if x["beta"] == -0.001)
    shifts = {key: fine[key] - L(original[key]) for key in keys}
    allowance = 3 * L(SPEC["PE_recovery_bound_J"])
    check(
        all(abs(x) + allowance <= L(SPEC["allocation_budget_J"]) for x in shifts.values()),
        "original allocation comparison at the negative sign",
    )
    refined_baseline = sum(L(x["mixing_work_J"]) for x in budget["cases"]["0.0"]["half_steps"])
    fine_effect = fine["mixing_work_J"] - refined_baseline
    path = OUT / "negative-refined-reference.json"
    path.write_text(
        json.dumps(
            dict(
                negative_reference_verified=True,
                cases=case["half_steps"],
                fine_total={k: float(v) for k, v in fine.items()},
                fine_effect_J=float(fine_effect),
            ),
            indent=2,
        )
        + "\n"
    )
    report["negative_refinement"] = ref(path)
    first_stage = case["runs"][0]["result"]
    midpoint = case["runs"][2]["result"]
    momentum, source = invoke(
        "corrected",
        "negative-full",
        dict(beta=-0.001, predictor_initial=first_stage, predictor_midpoint=midpoint, dt_mom=900.0, dt_tracer=43200.0),
        face_base,
    )
    report["native_stages"] += momentum["native_friction_stage_calls"]
    scheduled, root = invoke(
        "scheduled",
        "negative-full",
        dict(
            earlier_causal_result=SPEC["earlier_causal_result"],
            negative_refinement=report["negative_refinement"],
            negative_full_momentum=source,
            causal_first_half={"-0.001": first_stage},
        ),
        correction,
    )
    report["physical_roots"] += scheduled["physical_roots"]
    check(
        momentum["shared_face_work_verified"] and scheduled["causal_work_timing_response_passed"],
        "negative causal matched-time comparison",
    )
    check(report["native_stages"] == 3 and report["physical_roots"] == 5, "bounded negative comparison")
    report.update(
        status="verified",
        stage="complete",
        negative_causal_time_passed=True,
        negative_correction=root,
        effect_J=scheduled["scheduled_effect_J"],
        refined_effect_J=scheduled["fine_effect_J"],
        miss_J=scheduled["response_miss_J"],
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(
    json.dumps(
        {
            k: report.get(k)
            for k in (
                "status",
                "stage",
                "beta",
                "case_label",
                "native_stages",
                "physical_roots",
                "cross_column_response_time_verified",
                "error",
            )
        }
    )
)
if report["status"] != "verified":
    raise SystemExit(1)
