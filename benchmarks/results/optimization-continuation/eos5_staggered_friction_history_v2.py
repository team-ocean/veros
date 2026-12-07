"""Reconstruct archived implicit vertical friction on four staggered faces."""
from pathlib import Path
import hashlib
import json
import sys
import time
import traceback
import numpy as np

B = Path(__file__).resolve().parent
SP = B / "eos5-staggered-friction-history-v2-specification.json"
SPEC = json.loads(SP.read_text())
sys.path.insert(0,SPEC["mpmath_path"])
import mpmath as mp
from eos5_column_reference_v2 import exact

mp.mp.dps = 80
OUT = B / "eos5-staggered-friction-history-v2-cpu"
OUT.mkdir(exist_ok=False)
start = time.perf_counter()
r = dict(status="running",checks=[],face_solves=0,new_root_solves=0,new_AD=0)
EPS = exact(np.finfo(float).eps)

def ref(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def checked(record):
    path = Path(record["path"])
    assert ref(path) == record, path
    return path

def load(record):
    return json.loads(checked(record).read_text())

def save():
    r["seconds"] = time.perf_counter()-start
    (OUT/"result.json").write_text(json.dumps(r,indent=2)+"\n")

def check(value, name):
    r["checks"].append(dict(name=name,passed=bool(value)))
    save()
    assert value,name

def numeric(values):
    return [float(x) for x in values]

try:
    checked(SPEC["producer"])
    for dep in SPEC["sources"]:
        checked(dep)
    meta = load(SPEC["archive_result"])
    settings = meta["response_settings"]
    check(settings["enable_implicit_vert_friction"] and not settings["enable_explicit_vert_friction"]
          and not settings["enable_TEM_friction"] and not settings["enable_partial_cells"]
          and settings["enable_conserve_energy"],"archived implicit vertical friction and complete cells")
    selected = load(SPEC["selected_column"])["selected"]
    alignment = load(SPEC["aligned_column"])["time_alignment"]
    i,j = selected["native_index"]
    dim = settings["nz"]
    bottom = selected["kbot"] - 1
    dt = exact(settings["dt_mom"])
    fields = ("tau","taum1","time","kbot","u","v","dzt","dzw","dxt","dxu","area_t","area_v",
              "maskU","maskV","kappaM","K_diss_v","tke","Nsqr")
    with np.load(checked(SPEC["state"]),allow_pickle=False) as z:
        state = {name:z[name] for name in fields}
    tau, previous = int(state["tau"]), int(state["taum1"])
    check(tau == alignment["current_water_index"] and previous == alignment["preceding_water_index"]
          and float(state["time"]) == alignment["current_time_seconds"]
          and int(state["kbot"][i,j]) == bottom+1,"matched saved water and friction history")
    check(meta["comparisons"][-1]["production_state"] == SPEC["state"],"archived forward state lineage")
    h = list(map(exact,state["dzt"]))
    d = list(map(exact,state["dzw"]))
    area = exact(state["area_t"][i,j])
    power = [mp.mpf(0)]*dim
    history = [mp.mpf(0)]*dim
    stress_equivalent = [mp.mpf(0)]*dim
    actual_kinetic_power = [mp.mpf(0)]*dim
    faces = (
        ("u",i-1,j,i,j,exact(state["dxu"][i-1])/(2*exact(state["dxt"][i]))),
        ("u",i,j,i+1,j,exact(state["dxu"][i])/(2*exact(state["dxt"][i]))),
        ("v",i,j-1,i,j,exact(state["area_v"][i,j-1])/(2*area)),
        ("v",i,j,i,j+1,exact(state["area_v"][i,j])/(2*area)),
    )
    r["faces"] = []
    for component,x,y,x1,y1,weight in faces:
        face_bottom = max(int(state["kbot"][x,y]),int(state["kbot"][x1,y1]))-1
        mask = state["mask"+component.upper()][x,y]
        if state["kbot"][x,y] == 0 or state["kbot"][x1,y1] == 0:
            check(not np.any(mask), f"native dry face {component}/{x}/{y}")
            r["faces"].append(dict(component=component,index=[x,y],dry=True,weight=float(weight),
                                   kinetic_work_per_area=0,stored_form_work_per_area=0))
            continue
        check(face_bottom>=0 and np.array_equal(mask,np.arange(dim)>=face_bottom),
              f"wet face geometry {component}/{x}/{y}")
        old = [exact(float(q)) for q in state[component][x,y,face_bottom:,previous]]
        n=len(old)
        matrix = mp.eye(n)
        diffusivity = [(exact(state["kappaM"][x,y,k])+exact(state["kappaM"][x1,y1,k]))/2
                       for k in range(face_bottom,dim-1)]
        for l,mu in enumerate(diffusivity):
            k=face_bottom+l
            f=dt*mu/d[k]
            matrix[l,l]+=f/h[k]
            matrix[l,l+1]-=f/h[k]
            matrix[l+1,l]-=f/h[k+1]
            matrix[l+1,l+1]+=f/h[k+1]
        new = list(mp.lu_solve(matrix,mp.matrix(old)))
        r["face_solves"]+=1
        face_credit = mp.mpf(0)
        face_native_power = mp.mpf(0)
        for l,mu in enumerate(diffusivity):
            k=face_bottom+l
            incoming=(old[l+1]-old[l])/d[k]
            after=(new[l+1]-new[l])/d[k]
            centered=(incoming+after)/2
            diagnostic=mu*incoming*after
            credit=mu*after*centered
            power[k]+=weight*diagnostic
            history[k]+=weight*centered**2
            stress_equivalent[k]+=weight*incoming*after
            actual_kinetic_power[k]+=weight*credit
            face_credit+=dt*d[k]*credit
            face_native_power+=dt*d[k]*diagnostic
        loss = sum(h[face_bottom+l]*(old[l]**2-new[l]**2)/2 for l in range(n))
        scale = sum(h[face_bottom+l]*(old[l]**2+new[l]**2)/2 for l in range(n))
        check(abs(loss-face_credit)<=500*EPS*scale,f"independent resolved kinetic work {component}/{x}/{y}")
        r["faces"].append(dict(component=component,index=[x,y],bottom=face_bottom,weight=float(weight),
                               kinetic_work_per_area=float(loss),stored_form_work_per_area=float(face_native_power),
                               kinetic_work_minus_stored_form_per_area=float(loss-face_native_power)))
    archived=[exact(x) for x in state["K_diss_v"][i,j]]
    slots = range(bottom,dim)
    gap=max(abs(power[k]-archived[k]) for k in slots)
    bound=500*EPS*max(abs(power[k]) for k in slots)
    r.update(phase=dict(current=tau,previous=previous,archived_momentum_seconds=float(dt),
                        archive_sample_step=meta["comparisons"][-1]["step"]),
             native_power=numeric(archived[bottom:]), reconstructed_power=numeric(power[bottom:]),
             maximum_power_error=float(gap),power_bound=float(bound))
    check(gap<=bound,"archived friction power from reconstructed staggered velocities")
    N=state["Nsqr"][i,j,bottom:,tau]
    energy=state["tke"][i,j,bottom:,tau]
    check(np.all(N>0) and np.all(energy>0),"positive stratification and energy for current-viscosity diagnostic")
    raw = settings["c_k"]*energy*np.sqrt(2/N)
    mu = np.maximum(settings["kappaM_min"],raw)
    before_pr = np.clip(6.6*N / np.maximum(np.asarray(numeric(archived[bottom:]))/mu,1e-12),1,10)
    actual_pr = np.clip(6.6*N / np.maximum(numeric(history[bottom:]),1e-12),1,10)
    r.update(preceding_midpoint_shear_squared=numeric(history[bottom:]),
             preceding_unweighted_viscosity_normalization=numeric(stress_equivalent[bottom:]),
             actual_kinetic_power=numeric(actual_kinetic_power[bottom:]),
             total_archived_power_W=float(exact(settings["rho_0"])*area*sum(power[k]*d[k] for k in slots)),
             total_actual_kinetic_loss_W=float(exact(settings["rho_0"])*area*sum(actual_kinetic_power[k]*d[k] for k in slots)),
             Pr_using_current_viscosity=before_pr.tolist(),Pr_using_preceding_centered_shear=actual_pr.tolist())
    check(len(r["faces"])==4 and r["face_solves"]<=4,"bounded four-face reconstruction")
    r.update(status="verified",staggered_friction_lineage_verified=True,
             scope="Archived native backward-Euler friction stage. The midpoint shear is a distinct diagnostic; the archived old-by-new power and actual kinetic work are reported separately.")
except Exception:
    r.update(status="failed",error=traceback.format_exc())
finally:
    r.update(producer=ref(Path(__file__)),specification=ref(SP))
    save()
print(json.dumps({k:r.get(k) for k in ("status","maximum_power_error","power_bound",
     "total_archived_power_W","total_actual_kinetic_loss_W","Pr_using_current_viscosity",
     "Pr_using_preceding_centered_shear","error")}))
if r["status"]!="verified":
    raise SystemExit(1)
