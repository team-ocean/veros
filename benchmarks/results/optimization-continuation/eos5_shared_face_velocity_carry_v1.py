"""Recover first-interval face endpoints via independent high-precision tridiagonal solves."""
import os
os.environ["VEROS_BACKEND"] = "numpy"
from pathlib import Path
import hashlib
import json
import time
import traceback
import numpy as np

from veros.state import get_default_state
from veros.core.tke import set_tke_diffusivities_kernel

B = Path(__file__).resolve().parent
SP = B / "eos5-shared-face-velocity-carry-v1-specification.json"
SPEC = json.loads(SP.read_text())
OUT = B / "eos5-shared-face-velocity-carry-v1-cpu"
OUT.mkdir(exist_ok=False)
L = np.longdouble
EPS = L(np.finfo(float).eps)
START = time.perf_counter()
r = dict(status="running", checks=[], native_friction_stage_calls=0, new_full_steps=0, new_AD=0)

def ref(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def checked(record):
    path = Path(record["path"])
    assert ref(path) == record,path
    return path

def load(record):
    return json.loads(checked(record).read_text())

def save():
    r["seconds"] = time.perf_counter() - START
    (OUT/"result.json").write_text(json.dumps(r,indent=2) + "\n")

def check(value, name):
    r["checks"].append(dict(name=name, passed=bool(value)))
    save()
    assert value,name

def map_to_tracer(u, v, archive):
    dxu, dxt = archive["dxu"].astype(L), archive["dxt"].astype(L)
    area, varea = archive["area_t"].astype(L), archive["area_v"].astype(L)
    zonal = (dxu[2:-2,None,None]*u[2:-2,2:-2] + dxu[1:-3,None,None]*u[1:-3,2:-2]) / (2*dxt[2:-2,None,None])
    meridional = (varea[2:-2,2:-2,None]*v[2:-2,2:-2] + varea[2:-2,1:-3,None]*v[2:-2,1:-3]) / (2*area[2:-2,2:-2,None])
    return zonal + meridional

try:
    checked(SPEC["producer"])
    for src in SPEC["sources"]:
        checked(src)
    metadata = load(SPEC["archive_result"])
    archived_handoff = load(SPEC["prior_handoff"])
    check(archived_handoff["native_friction_handoff_verified"], "verified preceding work and shear")
    settings = dict(metadata["response_settings"],dt_mom=900.,dt_tracer=43200.)
    check(settings["enable_cyclic_x"] and not settings["enable_partial_cells"]
          and settings["enable_implicit_vert_friction"] and not settings["enable_explicit_vert_friction"]
          and not settings["enable_TEM_friction"],"archived implicit vertical diffusion stage")
    with np.load(checked(SPEC["state"]),allow_pickle=False) as z:
        fields = ("u","v","du_mix","dv_mix","kappaM","K_diss_v","dzt","dzw","kbot","maskT","maskU","maskV","maskW",
                  "dxt","dxu","area_t","area_u","area_v","tau","taum1","taup1","zw","ht","tke","Nsqr","mxl","sqrttke","Prandtlnumber","zt","temp","salt","eke","eke_diss_iw")
        data = {k:z[k] for k in fields}
    previous, current, unused = (int(data[k]) for k in ("tau","taup1","taum1"))
    state = get_default_state()
    relevant = ("nx","ny","nz","enable_cyclic_x","enable_partial_cells","dt_mom","dt_tracer",
                "enable_tke","enable_eke","enable_idemix","enable_conserve_energy","tke_mxl_choice","mxl_min",
                "c_k","kappaM_min","kappaM_max","kappaH_min","enable_kappaH_profile","enable_Prandtl_tke")
    with state.settings.unlock():
        for key in relevant:
            setattr(state.settings,key,settings[key])
    state.initialize_variables()
    vs = state.variables
    with vs.unlock():
        for key in ("u","v","du_mix","dv_mix","kappaM","dzt","dzw","kbot","maskT","maskU","maskV","dxt","dxu","area_t","area_v","maskW","zw","ht","tke","Nsqr","mxl","sqrttke","Prandtlnumber"):
            setattr(vs,key,data[key].copy())
        vs.K_diss_v = np.zeros_like(data["K_diss_v"])
        vs.tau = previous
        vs.taup1 = current
        vs.taum1 = unused
    viscosity = np.asarray(set_tke_diffusivities_kernel(state).kappaM)
    check(np.all(np.isfinite(viscosity)) and np.all(viscosity >= settings["kappaM_min"]),
          "finite native incoming viscosity")
    data["kappaM"] = viscosity
    with vs.unlock():
        vs.kappaM = viscosity
    import sys
    sys.path.insert(0,SPEC["mpmath_path"])
    import mpmath as mp
    from eos5_column_reference_v2 import exact
    mp.mp.dps=80

    old_stage=load(SPEC["first_stage"])
    first_root=load(SPEC["first_root"])
    check(old_stage["shared_face_work_verified"] and first_root["shared_face_mixing_verified"],
          "verified first shared-face interval")
    saved={}
    for c in old_stage["columns"]:
        with np.load(checked(c["handoff"]),allow_pickle=False) as z:
            i,j=c["index"]
            k=int(data["kbot"][i,j])-1
            check(np.array_equal(viscosity[i,j,k:],z["incoming_viscosity"]),
                  "identical viscosity from the immutable incoming archive")
    rho=exact(settings["rho_0"])
    h=list(map(exact,data["dzt"]))
    d=list(map(exact,data["dzw"]))
    step=exact(settings["dt_mom"])
    r["faces"]=[]
    r["reference_solves"]=0
    for face in old_stage["face_ledger"]:
        component=face["axis"]
        x,y=face["index"]
        xx,yy=(x+1,y) if component=="u" else (x,y+1)
        mask=data["mask"+component.upper()][x,y]
        k=int(np.argmax(mask)) if any(mask) else len(mask)
        old_f=data[component][x,y,:,previous]
        endpoint=old_f.copy()
        loss=mp.mpf(0)
        bound=mp.mpf(0)
        if k < len(mask):
            check(np.all(mask[k:]),"contiguous wet face")
            initial=mp.matrix([exact(v) for v in old_f[k:]])
            size=len(initial)
            mat=mp.eye(size)
            for it in range(size-1):
                lev=k+it
                conductance=(exact(viscosity[x,y,lev])+exact(viscosity[xx,yy,lev]))/(2*d[lev])
                a0=step*conductance/h[lev]
                a1=step*conductance/h[lev+1]
                mat[it,it]+=a0
                mat[it,it+1]-=a0
                mat[it+1,it]-=a1
                mat[it+1,it+1]+=a1
            updated=mp.lu_solve(mat,initial)
            measure=rho*exact(data["area_"+component][x,y])
            loss=measure*sum(h[k+t]*(initial[t]**2-updated[t]**2)/2 for t in range(size))
            scale=measure*sum(h[k+t]*(initial[t]**2+updated[t]**2)/2 for t in range(size))
            bound=500*exact(EPS)*scale
            endpoint[k:]=[float(v) for v in updated]
            r["reference_solves"]+=1
        check(abs(loss-exact(face["loss_J"]))<=bound,"independent face kinetic loss "+str((component,x,y)))
        key=f"{component}-{x}-{y}"
        saved[key]=endpoint
        r["faces"].append(dict(axis=component,index=[x,y],wet_levels=len(mask)-k,
                               independent_work_J=float(loss),roundoff_bound_J=float(bound)))
    artifact=OUT/"independent-first-interval-face-endpoints.npz"
    np.savez_compressed(artifact,**saved)
    check(len(saved)==7 and r["native_friction_stage_calls"]==0 and r["reference_solves"]<=7,
          "bounded carry reconstruction")
    r.update(status="verified",stage="complete",first_face_carry_verified=True,face_endpoints=ref(artifact),
             scope="First momentum endpoints reconstructed independently and checked against the saved physical face losses. No native momentum rerun.")
except Exception:
    r.update(status="failed",error=traceback.format_exc())
finally:
    r.update(producer=ref(Path(__file__)),specification=ref(SP))
    save()
print(json.dumps({k:r.get(k) for k in ("status","archived_friction_maximum_error","mapped_minus_resolved_J",
    "work_error_bound_J","native_minus_resolved_J","mapped_work_J","shared_face_work_verified","error")}))
if r["status"]!="verified":
    raise SystemExit(1)
