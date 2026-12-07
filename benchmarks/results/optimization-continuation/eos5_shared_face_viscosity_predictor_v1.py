"""Test a full momentum step using only its own causal midpoint predictor."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
import traceback

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-shared-face-viscosity-predictor-v1"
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
    child = dict(
        base, producer=ref(worker), out=str(destination), dt_mom=SPEC["dt_mom"], dt_tracer=SPEC["dt_tracer"], **settings
    )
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
    reference = load(SPEC["retained_refinement"])
    diagnosis = load(SPEC["averaged_work_diagnostic"])
    check(
        reference["status"] == "failed"
        and reference["stage"] == "matched-time-accuracy"
        and diagnosis["averaged_viscosity_passed"],
        "retained paired time miss and independently resolved average-work diagnostic",
    )
    metrics = (
        "mixing_work_J",
        "dissipation_J",
        "friction_credit_J",
        "finite_enthalpy_change_J",
        "nonlinear_pressure_conversion_J",
        "physical_TKE_final_J",
    )
    east = [30, 5]
    work_baseline = None
    mixing_baseline = None
    for beta in (0.0, 0.001):
        label = str(beta)
        report["beta"] = label
        report["cases"][label] = case = dict(runs=[])
        retained = reference["cases"][label]
        initial = retained["runs"][0]["result"]
        midpoint = retained["runs"][2]["result"]
        momentum, measured = invoke(
            "momentum", label, dict(beta=beta, predictor_initial=initial, predictor_midpoint=midpoint), face_base
        )
        report["native_stages"] += momentum["native_friction_stage_calls"]
        shared = next(f for f in momentum["face_ledger"] if f["shared"])
        sent = L(next(o["allocated_loss_J"] for o in shared["owners"] if o["column"] == east))
        case["east_shared_work_J"] = float(sent)
        if beta == 0:
            work_baseline = sent
        else:
            measure = sent - work_baseline
            error = abs(measure - L(diagnosis["candidate_response_J"]))
            case.update(shared_work_effect_J=float(measure), candidate_work_error_J=float(error))
            check(error <= L(".01"), "native predictor recovers independent averaged face response")
        cooked, _ = invoke("mixing", label, dict(measured_work=measured), mix_base)
        report["physical_roots"] += cooked["physical_roots"]
        endpoint = next(c["physical"] for c in cooked["columns"] if c["index"] == east)
        case["east_physical"] = endpoint
        shifts = {key: L(endpoint[key]) - L(retained["fine_total"][key]) for key in metrics}
        allowance = 3 * L(SPEC["PE_recovery_bound_J"])
        allocation = L(SPEC["allocation_budget_J"])
        case.update(
            allocation_shifts_J={k: float(v) for k, v in shifts.items()},
            allocation_bound_J=float(allocation),
            allocation_passed=bool(all(abs(v) + allowance <= allocation for v in shifts.values())),
        )
        report["stage"] = "allocation-accuracy"
        check(case["allocation_passed"], "original paired allocation budget")
        if beta == 0:
            mixing_baseline = L(endpoint["mixing_work_J"])
        else:
            effect = L(endpoint["mixing_work_J"]) - mixing_baseline
            fine = L(retained["fine_effect_J"])
            shift = effect - fine
            bound = L(SPEC["response_budget_J"])
            allowance = 6 * L(SPEC["PE_recovery_bound_J"])
            case.update(
                predicted_mixing_effect_J=float(effect),
                fine_effect_J=float(fine),
                response_shift_J=float(shift),
                response_budget_J=float(bound),
                response_allowance_J=float(allowance),
                relative_shift=float(abs(shift / fine)),
                response_passed=bool(abs(shift) + allowance <= bound),
            )
            report["stage"] = "matched-time-accuracy"
            check(case["response_passed"], "original paired mixing-response time criterion")
        save()
    check(report["native_stages"] == 2 and report["physical_roots"] == 4, "bounded candidate correction")
    report.update(status="verified", stage="complete", averaged_viscosity_mixing_response_verified=True)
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
                "averaged_viscosity_mixing_response_verified",
                "error",
            )
        }
    )
)
if report["status"] != "verified":
    raise SystemExit(1)
