"""Compare the signed cross-column mixing response at a matched time."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
import traceback

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-shared-face-response-time-v1"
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
    child = dict(base, producer=ref(worker), out=str(destination),
                 dt_mom=SPEC["dt_mom"], dt_tracer=SPEC["dt_tracer"], **settings)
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
    finite = load(SPEC["coarse_response"])
    coarse = load(SPEC["coarse_baseline"])
    check(finite["eastern_mixing_response_verified"] and coarse["shared_face_mixing_verified"],
          "verified signed coarse effects and baseline")
    coords = [30, 5]
    metrics = ("mixing_work_J", "dissipation_J", "friction_credit_J", "finite_enthalpy_change_J",
               "nonlinear_pressure_conversion_J", "physical_TKE_final_J")
    base = next(c["physical"] for c in coarse["columns"] if c["index"] == coords)
    coarse_points = {0.: base, **{x["beta"]:x["physical"] for x in finite["cases"]}}
    fine_baseline = None

    for beta in (0.,.001,-.001):
        beta_label = str(beta)
        report["beta"] = beta_label
        runs = []
        report["cases"][beta_label] = case = dict(runs=runs, half_steps=[])
        prev_stage = None
        prev_root = None
        for half in (1, 2):
            label = f"{beta:+g}-half-{half}"
            stage_args = dict(beta=beta)
            if prev_stage is not None:
                stage_args.update(previous_stage=prev_stage, previous_root=prev_root)
            momentum, prev_stage = invoke("momentum", label, stage_args, face_base)
            report["native_stages"] += momentum["native_friction_stage_calls"]
            step, prev_root = invoke("mixing", label, dict(measured_work=prev_stage), mix_base)
            report["physical_roots"] += step["physical_roots"]
            check(momentum["shared_face_work_verified"] and step["shared_face_mixing_verified"],
                  "verified ownership and both physical roots")
            east = next(c["physical"] for c in step["columns"] if c["index"] == coords)
            case["half_steps"].append(east)
            check(report["native_stages"] <= 6 and report["physical_roots"] <= 12,
                  "bounded physical stages and roots")
        fine = {key: (L(case["half_steps"][-1][key]) if key == "physical_TKE_final_J"
                      else sum(L(half[key]) for half in case["half_steps"]))
                for key in metrics}
        with np.load(checked(case["half_steps"][-1]["endpoint"]), allow_pickle=False) as carry:
            check(float(carry["elapsed_source"]) == 900 and float(carry["elapsed_tracer"]) == 43200,
                  "same physical clocks as the coarse response")
        point = coarse_points[beta]
        shifts = {key:fine[key]-L(point[key]) for key in metrics}
        allocation_allowance = 3*L(SPEC["PE_recovery_bound_J"])
        allocation_budget = L(SPEC["allocation_budget_J"])
        case.update(fine_total={k:float(v) for k,v in fine.items()},
                    allocation_shifts_J={k:float(v) for k,v in shifts.items()},
                    allocation_bound_J=float(allocation_budget),
                    allocation_passed=bool(all(abs(v)+allocation_allowance <= allocation_budget for v in shifts.values())))
        report["stage"] = "matched-time-accuracy"
        check(case["allocation_passed"], f"original relative allocation budget at beta={beta}")
        if beta == 0:
            fine_baseline = fine["mixing_work_J"]
        else:
            fine_effect = fine["mixing_work_J"] - fine_baseline
            original_effect = L(point["mixing_work_J"]) - L(base["mixing_work_J"])
            error = fine_effect-original_effect
            allowed = L(SPEC["response_budget_J"])
            allowance = 6*L(SPEC["PE_recovery_bound_J"])
            case.update(coarse_effect_J=float(original_effect),fine_effect_J=float(fine_effect),
                        response_shift_J=float(error),response_budget_J=float(allowed),
                        fraction_of_original_response=float(abs(error)/abs(original_effect)),
                        response_allowance_J=float(allowance),
                        response_passed=bool(abs(error)+allowance <= allowed))
            check(case["response_passed"], f"original relative paired response budget at beta={beta}")
        save()
    report.update(status="verified", stage="complete", cross_column_response_time_verified=True)
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k:report.get(k) for k in (
    "status","stage","beta","case_label","native_stages","physical_roots","cross_column_response_time_verified","error")}))
if report["status"] != "verified":
    raise SystemExit(1)
