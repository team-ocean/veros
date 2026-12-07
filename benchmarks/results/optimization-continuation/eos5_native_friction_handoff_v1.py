"""Check conservative friction work using one native momentum stage."""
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

B = Path(__file__).resolve().parent
SP = B / "eos5-native-friction-handoff-v1-specification.json"
SPEC = json.loads(SP.read_text())
OUT = B / "eos5-native-friction-handoff-v1-cpu"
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
    previous_check = load(SPEC["staggered_result"])
    check(previous_check["staggered_friction_lineage_verified"],"independent selected-column reference")
    settings = metadata["response_settings"]
    check(settings["enable_cyclic_x"] and not settings["enable_partial_cells"]
          and settings["enable_implicit_vert_friction"] and not settings["enable_explicit_vert_friction"]
          and not settings["enable_TEM_friction"],"archived implicit vertical diffusion stage")
    with np.load(checked(SPEC["state"]),allow_pickle=False) as z:
        fields = ("u","v","du_mix","dv_mix","kappaM","K_diss_v","dzt","dzw","kbot","maskT","maskU","maskV","maskW",
                  "dxt","dxu","area_t","area_u","area_v","tau","taum1","taup1")
        data = {k:z[k] for k in fields}
    previous, current, unused = (int(data[k]) for k in ("taum1","tau","taup1"))
    state = get_default_state()
    relevant = ("nx","ny","nz","enable_cyclic_x","enable_partial_cells","dt_mom","dt_tracer",
                "enable_tke","enable_eke","enable_idemix","enable_conserve_energy")
    with state.settings.unlock():
        for key in relevant:
            setattr(state.settings,key,settings[key])
    state.initialize_variables()
    vs = state.variables
    with vs.unlock():
        for key in ("u","v","du_mix","dv_mix","kappaM","dzt","dzw","kbot","maskT","maskU","maskV","dxt","dxu","area_t","area_v"):
            setattr(vs,key,data[key].copy())
        vs.K_diss_v = np.zeros_like(data["K_diss_v"])
        vs.tau = previous
        vs.taup1 = current
        vs.taum1 = unused
    out = implicit_vert_friction(state)
    r["native_friction_stage_calls"] += 1
    interior = (slice(2,-2),slice(2,-2))
    recorded = data["K_diss_v"][interior]
    native = np.asarray(out.K_diss_v)[interior]
    diagnostic_scale = L(np.max(np.abs(recorded)))
    diagnostic_gap = L(np.max(np.abs(native-recorded)))
    r.update(archived_friction_maximum_error=float(diagnostic_gap),archived_friction_bound=float(500*EPS*diagnostic_scale))
    check(diagnostic_gap <= 500*EPS*diagnostic_scale, "native stage reproduces archived friction")
    work_fields = []
    shear_fields = []
    weights = []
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
        work_fields.append(work); shear_fields.append(shear); weights.append(cell_measure)
    mapped = map_to_tracer(*work_fields,data)
    carried = map_to_tracer(*shear_fields,data)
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
    local=mapped[i-2,j-2,k:]
    local_shear=carried[i-2,j-2,k:]
    for name,actual,expected in (
        ("work",local,previous_check["actual_kinetic_power"]),
        ("preceding shear",local_shear,previous_check["preceding_midpoint_shear_squared"]),
    ):
        expected=np.asarray(expected,dtype=L)
        check(np.max(np.abs(actual-expected))<=500*EPS*np.max(np.abs(expected)),
              "matches independent 80-digit selected column "+name)
    artifact=OUT/"separate-friction-work-and-shear.npz"
    np.savez_compressed(artifact, kinetic_power=np.asarray(mapped,dtype=float),
                        preceding_shear_squared=np.asarray(carried,dtype=float),
                        native_friction_power=native)
    r.update(status="verified",native_friction_handoff_verified=True,handoff=ref(artifact),
             scope="One native archived backward-Euler momentum friction stage. Mapped conservative work and preceding shear are stored separately.")
except Exception:
    r.update(status="failed",error=traceback.format_exc())
finally:
    r.update(producer=ref(Path(__file__)),specification=ref(SP))
    save()
print(json.dumps({k:r.get(k) for k in ("status","archived_friction_maximum_error","mapped_minus_resolved_J",
    "work_error_bound_J","native_minus_resolved_J","mapped_work_J","native_friction_handoff_verified","error")}))
if r["status"]!="verified":
    raise SystemExit(1)
