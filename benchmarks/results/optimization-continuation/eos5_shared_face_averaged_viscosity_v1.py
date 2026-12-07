"""Test the shared-work response with time-average viscosity in one momentum solve."""
from pathlib import Path
import hashlib
import json
import sys
import time
import traceback

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-shared-face-averaged-viscosity-v1"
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
        original_u=states["u"][29,5,-n:,int(states["tau"])]
        check(sum(states["maskU"][29,5])==n,"same shared wind-free velocity face")
    settings = load(SPEC["historical_parent"])["response_settings"]
    rho = settings["rho_0"]
    dt = mp.mpf(900)

    def viscosity(stage):
        west,east = (arrays(column["handoff"])["incoming_viscosity"]
                     for column in stage["columns"])
        return list(map(exact,west[offset:-1])),list(map(exact,east[:-1]))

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
        flux_work=mp.mpf(0)
        for j,(x,y) in enumerate(zip(kw,ke)):
            sold=(old[j+1]-old[j])/exact(d[j])
            snew=(new[j+1]-new[j])/exact(d[j])
            flux_work+=dt*norm*exact(d[j])*(x+y)/2*snew*(sold+snew)/2
        check(abs(loss-flux_work)<=bound,"physical work recovered by both kinetic and stress budgets")
        return loss,bound

    values=[]
    for first,second in zip(stage1,stage2):
        initial_w,initial_e=viscosity(first)
        mid_w,mid_e=viscosity(second)
        avg_w=[(a+b)/2 for a,b in zip(initial_w,mid_w)]
        avg_e=[(a+b)/2 for a,b in zip(initial_e,mid_e)]
        check(all(exact(settings["kappaM_min"])<=v<exact(settings["kappaM_max"]) for v in avg_w+avg_e),
              "average keeps all coefficients inside the physical bounds")
        values.append(face_loss(original_u,avg_w,avg_e)[0])
    retained=load(SPEC["time_diagnosis"])
    fine=exact(retained["first_half_shared_work_response_J"])+exact(retained["second_half_shared_work_response_J"])
    response=values[1]-values[0]
    error=abs(response-fine)
    allowed=mp.mpf(".01")*abs(fine)
    passed=error+mp.mpf(".01")<=allowed
    report.update(status="verified",averaged_viscosity_diagnostic_executed=True,averaged_viscosity_passed=bool(passed),
                  candidate_response_J=float(response),fine_response_J=float(fine),relative_error=float(error/abs(fine)),
                  response_budget_J=float(allowed),scope="Diagnostic using the two saved half-step viscosities, not a self-consistent model or a rerun of the failed time gate.")
    check(report["face_solves"]==2,"bounded diagnostic")
except Exception:
    report.update(status="failed",error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__),specification=ref(SP))
    save()
print(json.dumps({k:report.get(k) for k in ("status","averaged_viscosity_passed","candidate_response_J",
                                              "fine_response_J","relative_error","error")}))
if report["status"] != "verified":
    raise SystemExit(1)
