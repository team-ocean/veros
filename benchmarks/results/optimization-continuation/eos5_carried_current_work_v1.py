"""Produce newly owned momentum work from the carried coastal column."""
import os
os.environ["VEROS_BACKEND"] = "numpy"
from pathlib import Path
import hashlib
import json
import time
import traceback
import numpy as np

from veros.state import get_default_state
from veros.core.friction import implicit_vert_friction
from veros.core.tke import set_tke_diffusivities_kernel

B = Path(__file__).resolve().parent
SP = B / "eos5-carried-current-work-v1-specification.json"
SPEC = json.loads(SP.read_text())
OUT = B / "eos5-carried-current-work-v1-cpu"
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
                  "dxt","dxu","area_t","area_u","area_v","tau","taum1","taup1","zw","ht","tke","Nsqr","mxl","sqrttke","Prandtlnumber")
        data = {k:z[k] for k in fields}
    previous, current, unused = (int(data[k]) for k in ("tau","taup1","taum1"))
    first = load(SPEC["first_decision"])
    check(first["status"]=="first_staged_mixing_with_owned_momentum_work_verified","accepted first interval")
    audit=load(first["results"]["eos5-staged-funded-mixing-audit-v2"])
    first_stage=load(first["results"]["eos5-staged-current-work-v1"])
    with np.load(checked(audit["physical"]["endpoint"]),allow_pickle=False) as old:
        carry={key:old[key] for key in old.files}
    with np.load(checked(first_stage["handoff"]),allow_pickle=False) as first_work:
        outgoing=np.asarray(first_work["shear_face_velocity_new"])
        check(np.array_equal(carry["preceding_shear"],first_work["outgoing_shear"]),
              "preceding shear from the exact saved momentum stage")
    with np.load(checked(audit["physical"]["accepted"]),allow_pickle=False) as root:
        Nnew=np.asarray(root["Nnew"])
    i,j=26,5
    k=int(data["kbot"][i,j])-1
    check(k==11 and np.all(carry["energy"]>0) and np.all(carry["EKE"]>=0)
          and float(carry["elapsed_source"])==settings["dt_mom"]
          and float(carry["elapsed_tracer"])==settings["dt_tracer"],"carried state at exact first endpoint")
    data["tke"][i,j,k:,previous]=carry["energy"]
    data["Nsqr"][i,j,k:,previous]=Nnew
    faces=(("u",i-1,j),("u",i,j),("v",i,j-1),("v",i,j))
    for velocity,(kind,x,y) in zip(outgoing,faces):
        wet=data["mask"+kind.upper()][x,y,k:]
        if np.any(wet):
            check(np.all(wet),"same complete wet face layers")
            data[kind][x,y,k:,previous]=velocity
        else:
            check(np.all(~wet),"native dry face unchanged")
    report_carry=ref(checked(audit["physical"]["endpoint"]))
    r["incoming_carry"]=report_carry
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
    out = implicit_vert_friction(state)
    r["native_friction_stage_calls"] += 1
    interior = (slice(2,-2),slice(2,-2))
    native = np.asarray(out.K_diss_v)[interior]
    work_fields = []
    shear_fields = []
    native_power_fields = []
    resolved = []
    scales = []
    h = data["dzt"].astype(L)
    d = data["dzw"].astype(L)
    dt = L(settings["dt_mom"])
    for component in ("u","v"):
        original = data[component][...,previous].astype(L)
        updated = np.asarray(getattr(out,component))[...,current].astype(L)
        mask = data["mask"+component.upper()]
        cell_measure = data["area_"+component][interior].astype(L)
        measure = cell_measure[...,None] * mask[interior] * h
        delta = updated - original
        loss = -np.sum(measure * delta[interior] * (updated[interior]+original[interior])/2,axis=2)
        scale = np.sum(measure * (original[interior]**2+updated[interior]**2)/2,axis=2)
        resolved.append(loss); scales.append(scale)
        before = np.diff(original,axis=2)/d[:-1]
        after = np.diff(updated,axis=2)/d[:-1]
        midpoint = (before+after)/2
        mu = data["kappaM"].astype(L)
        face_range = (slice(1,-2),slice(1,-2),slice(None,-1))
        neighbor = (slice(2,-1),slice(1,-2),slice(None,-1)) if component=="u" else (
                    slice(1,-2),slice(2,-1),slice(None,-1))
        between_wet = mask[...,1:] & mask[...,:-1]
        usable = between_wet[1:-2,1:-2]
        check(not np.any(between_wet[2:-2,[1,-3]]) if component=="v" else
              np.array_equal(between_wet[1,2:-2],between_wet[-3,2:-2]),"native exterior boundary " + component)
        face_mu = (mu[face_range]+mu[neighbor])/2
        stress = face_mu * after[1:-2,1:-2]
        local_mid = midpoint[1:-2,1:-2]
        work = np.zeros(original.shape,dtype=L)
        shear = np.zeros_like(work)
        work[face_range] = np.where(usable, stress * local_mid, 0)
        shear[face_range] = np.where(usable, local_mid**2, 0)
        check(np.all(work[...,:-1][~between_wet] == 0),"dry interfaces carry zero work " + component)
        if component=="u":
            seam = np.max(np.abs(work[1,2:-2]-work[-3,2:-2]))
            check(seam <= 500*EPS*np.max(np.abs(work)), "periodic face work is single valued")
        per_face = dt*cell_measure * np.sum(d*work[interior],axis=2)
        check(np.all(np.abs(per_face-loss) <= 500*EPS*scale),"original face kinetic work consistency " + component)
        reconstructed_native = np.zeros_like(work)
        reconstructed_native[face_range] = np.where(usable, stress*before[1:-2,1:-2],0)
        native_power_fields.append(reconstructed_native)
        work_fields.append(work)
        shear_fields.append(shear)
    mapped = map_to_tracer(*work_fields,data)
    carried = map_to_tracer(*shear_fields,data)
    reconstructed = map_to_tracer(*native_power_fields,data)
    check(np.max(np.abs(reconstructed-native)) <= 500*EPS*np.max(np.abs(native)),
          "native stage work lineage from fixed incoming viscosity")
    measure = data["area_t"][interior].astype(L)[...,None] * d
    check(np.all(mapped[~data["maskW"][interior]] == 0),"no registered work in dry tracer cells")
    mapped_work = dt*np.sum(measure*mapped)
    resolved_work = sum(np.sum(loss) for loss in resolved)
    original_work = dt*np.sum(measure*native.astype(L))
    tolerance = 500*EPS*sum(np.sum(scale) for scale in scales)
    r.update(mapped_minus_resolved_J=float((mapped_work-resolved_work)*L(settings["rho_0"])),
             work_error_bound_J=float(tolerance*L(settings["rho_0"])),
             native_minus_resolved_J=float((original_work-resolved_work)*L(settings["rho_0"])),
             mapped_work_J=float(mapped_work*L(settings["rho_0"])),
             resolved_work_J=float(resolved_work*L(settings["rho_0"])))
    check(abs(mapped_work-resolved_work)<=tolerance,"global mapped friction credit equals resolved kinetic loss")
    i,j=26,5
    k=int(data["kbot"][i,j])-1
    check(k==11 and np.all(data["maskW"][i,j,k:]),"same four wet levels")
    local = mapped[i-2,j-2,k:]
    check(np.all(local>=0) and local[-1]==0,"nonnegative physically owned local friction source")
    previous_shear = carry["preceding_shear"]
    check(np.any(previous_shear>0) and previous_shear[-1]==0,"retained preceding shear")
    artifact=OUT/"fixed-friction-work.npz"
    np.savez_compressed(artifact,
        friction_rate=np.asarray(local,dtype=float),
        preceding_shear=previous_shear,
        elapsed_source=carry["elapsed_source"],
        elapsed_tracer=carry["elapsed_tracer"],
        outgoing_shear=np.asarray(carried[i-2,j-2,k:],dtype=float),
        incoming_viscosity=viscosity[i,j,k:],
        widths=data["dzw"][k:],
        area=np.asarray(data["area_t"][i,j]),
        dt_mom=np.asarray(settings["dt_mom"]),
        dt_tracer=np.asarray(settings["dt_tracer"]),
        shear_face_velocity_old=np.stack([data["u"][i-1,j,k:,previous],data["u"][i,j,k:,previous],
                                         data["v"][i,j-1,k:,previous],data["v"][i,j,k:,previous]]),
        shear_face_velocity_new=np.stack([out.u[i-1,j,k:,current],out.u[i,j,k:,current],
                                         out.v[i,j-1,k:,current],out.v[i,j,k:,current]]))
    local_bound=500*EPS*sum(np.sum(scale[i-3:i-1,j-3:j-1]) for scale in scales)*L(settings["rho_0"])
    r.update(status="verified",stage="complete",fixed_current_work_verified=True,handoff=ref(artifact),
             friction_rate=np.asarray(local,dtype=float).tolist(),
             local_work_J=float(dt*L(settings["rho_0"])*L(data["area_t"][i,j])*np.sum(d[k:]*local)),
             local_work_roundoff_bound_J=float(local_bound),
             previous_water_index=previous,scope="Second isolated momentum stage on the carried coastal column and its wet faces. Neighboring tracer columns are prescribed from the archive.")
except Exception:
    r.update(status="failed",error=traceback.format_exc())
finally:
    r.update(producer=ref(Path(__file__)),specification=ref(SP))
    save()
print(json.dumps({k:r.get(k) for k in ("status","archived_friction_maximum_error","mapped_minus_resolved_J",
    "work_error_bound_J","native_minus_resolved_J","mapped_work_J","fixed_current_work_verified","error")}))
if r["status"]!="verified":
    raise SystemExit(1)
