"""Isolate the loss of western viscosity sensitivity at the midpoint."""
from pathlib import Path
import hashlib
import json
import sys
import time
import traceback

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-shared-face-time-diagnosis-v1"
SP = B / (STEM + "-specification.json")
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
sys.path.insert(0, SPEC["mpmath_path"])
import mpmath as mp
from eos5_column_reference_v2 import exact

mp.mp.dps = 80
start = time.perf_counter()
report = dict(status="running", checks=[], face_solves=0, new_native_stages=0, column_roots=0)


def ref(q):
    q = Path(q)
    return dict(path=str(q), sha256=hashlib.sha256(q.read_bytes()).hexdigest())


def checked(v):
    assert ref(v["path"]) == v, v["path"]
    return Path(v["path"])


def load(v):
    return json.loads(checked(v).read_text())


def arrays(v):
    with np.load(checked(v), allow_pickle=False) as z:
        return dict(z)


def save():
    report["seconds"] = time.perf_counter() - start
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(condition, name):
    report["checks"].append(dict(name=name, passed=bool(condition)))
    save()
    assert condition, name


def owner_work(stage):
    return next(face["owners"][1]["allocated_loss_J"] for face in stage["face_ledger"] if face["shared"])


try:
    checked(SPEC["producer"])
    run = load(SPEC["time_result"])
    source = load(SPEC["coarse_work_response"])
    check(run["status"] == "failed" and run["stage"] == "matched-time-accuracy"
          and not run["cases"]["0.001"]["response_passed"], "verified causal matched-time miss")
    cases = [run["cases"][beta] for beta in ("0.0","0.001")]
    stage1, stage2 = ([load(case["runs"][slot]["result"]) for case in cases] for slot in (0,2))
    check(all(stage["shared_face_work_verified"] for stage in (*stage1,*stage2)), "verified physical work at both resolutions")
    east = arrays(stage2[0]["columns"][1]["handoff"])
    west = arrays(stage2[0]["columns"][0]["handoff"])
    h, d = east["h"], east["d"][:-1]
    n = len(h)
    offset = len(west["h"]) - n
    axes = ("u",29,5)
    key = "-".join(map(str,axes))
    u0,u1 = (arrays(stage["face_endpoints"])[key][-n:] for stage in stage1)
    with np.load(checked(SPEC["archive"]),allow_pickle=False) as states:
        area=states["area_u"][29,5]
        check(sum(states["maskU"][29,5])==n,"same shared wind-free velocity face")
    settings = load(SPEC["historical_parent"])["response_settings"]
    rho = settings["rho_0"]
    dt = mp.mpf(450)

    def viscosity(stage):
        west,east = (arrays(column["handoff"])["incoming_viscosity"]
                     for column in stage["columns"])
        return list(map(exact,west[offset:-1])),list(map(exact,east[:-1]))

    w0,e0 = viscosity(stage2[0])
    w1,e1 = viscosity(stage2[1])
    w_first0,_ = viscosity(stage1[0])
    w_first1,_ = viscosity(stage1[1])
    held = [base + before - after for base,before,after in zip(w0,w_first1,w_first0)]
    check(all(exact(settings["kappaM_min"]) <= k < exact(settings["kappaM_max"]) for k in held),
          "held western viscosity increments stay inside original physical bounds")

    def face_loss(incoming,kw,ke):
        old=mp.matrix(list(map(exact,incoming)))
        mat=mp.eye(n)
        for j,(x,y) in enumerate(zip(kw,ke)):
            f=dt*(x+y)/(2*exact(d[j]))
            b0,b1=f/exact(h[j]),f/exact(h[j+1])
            mat[j,j]+=b0
            mat[j,j+1]-=b0
            mat[j+1,j]-=b1
            mat[j+1,j+1]+=b1
        new=mp.lu_solve(mat,old)
        report["face_solves"]+=1
        norm=exact(rho)*exact(area)/2
        loss=norm*sum(exact(h[j])*(old[j]**2-new[j]**2)/2 for j in range(n))
        bound=500*exact(np.finfo(float).eps)*norm*sum(
            exact(h[j])*(old[j]**2+new[j]**2)/2 for j in range(n))
        return loss,bound

    b0,bound0=face_loss(u0,w0,e0)
    b1,bound1=face_loss(u1,w1,e1)
    check(abs(b0-exact(owner_work(stage2[0])))<=bound0
          and abs(b1-exact(owner_work(stage2[1])))<=bound1,
          "80-digit independent midpoint work reproduces both native results")
    frozen,bound=face_loss(u1,held,e1)
    west_only,_=face_loss(u0,w1,e0)
    first=exact(owner_work(stage1[1]))-exact(owner_work(stage1[0]))
    second=b1-b0
    saved_coarse=exact(source["trials"]["0.001"]["work_J"])-exact(source["trials"]["0.0"]["work_J"])
    missing=saved_coarse-first-second
    check(missing > 0,"lost refined work is resolved and positive")
    recovered=frozen-b1
    total_effect=exact(run["cases"]["0.001"]["fine_total"]["friction_credit_J"])-exact(
                       run["cases"]["0.0"]["fine_total"]["friction_credit_J"])
    report.update(status="verified",midpoint_viscosity_diagnosis_verified=True,
                  coarse_shared_work_response_J=float(saved_coarse),first_half_shared_work_response_J=float(first),
                  second_half_shared_work_response_J=float(second),
                  refined_exterior_work_response_J=float(total_effect-first-second),
                  missing_work_response_J=float(missing),recovered_if_held_J=float(recovered),
                  recovery_fraction=float(recovered/missing),
                  refined_second_half_west_only_response_J=float(west_only-b0),
                  feedback_and_velocity_residual_J=float(b1-west_only),
                  dominant_attenuation=bool(recovered>missing/2),
                  scope="One held western viscosity increment counterfactual and its isolated work balance. Both model clocks, causal fields, and retained time miss remain unchanged.")
    check(report["face_solves"] == 4,"bounded independent midpoint diagnosis")
except Exception:
    report.update(status="failed",error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__),specification=ref(SP))
    save()
print(json.dumps({k:report.get(k) for k in ("status","recovery_fraction","refined_exterior_work_response_J",
                                           "dominant_attenuation","error")}))
if report["status"] != "verified":
    raise SystemExit(1)
