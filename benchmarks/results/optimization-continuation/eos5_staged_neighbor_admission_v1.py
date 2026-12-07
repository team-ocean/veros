"""Test whether the retained friction-history cases admit a wet neighbor."""
from pathlib import Path
import hashlib
import json
import time
import traceback
import numpy as np

B=Path(__file__).resolve().parent
SP=B/"eos5-staged-neighbor-admission-v1-specification.json"
SPEC=json.loads(SP.read_text())
OUT=B/"eos5-staged-neighbor-admission-v1-cpu"
OUT.mkdir(exist_ok=False)
START=time.perf_counter()
r=dict(status="running",checks=[],native_calls=0,roots=0,trajectories=0,new_AD=0)

def ref(path):
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def checked(record):
    path=Path(record["path"])
    assert ref(path)==record,path
    return path

def load(record):
    return json.loads(checked(record).read_text())

def save():
    r["seconds"]=time.perf_counter()-START
    (OUT/"result.json").write_text(json.dumps(r,indent=2)+"\n")

def check(value,name):
    r["checks"].append(dict(passed=bool(value),name=name))
    save()
    assert value,name

def describe(i,j,phase):
    bottom=int(a["kbot"][i,j])-1
    if bottom<0:
        return dict(index=[int(i),int(j)],wet_levels=0,reason=["dry"],old_domain=False)
    h=a["dzt"][bottom:]
    E=a["tke"][i,j,bottom:,phase]
    N=a["Nsqr"][i,j,bottom:,phase]
    donor=a["eke"][i,j,bottom:,phase]
    friction=a["K_diss_v"][i,j,bottom:]
    eddy=a["eke_diss_iw"][i,j,bottom:]
    reasons=[]
    if bottom<1 or len(h)<4: reasons.append("existing geometry scope")
    if np.any(E<=0): reasons.append("nonpositive turbulent energy")
    if np.any(N<=10e-12/6.6): reasons.append("outside stable stratification bound")
    if np.any(donor<0) or np.any(friction<0) or np.any(eddy<0): reasons.append("signed source or donor")
    out=dict(index=[int(i),int(j)],longitude=float(a["xt"][i]),latitude=float(a["yt"][j]),
             wet_levels=len(h),min_TKE=float(np.min(E)),min_stratification=float(np.min(N)))
    if not reasons:
        length=np.sqrt(2*E/N)
        raw=s["c_k"]*length*np.sqrt(E)
        if np.any(length<=s["mxl_min"]) or np.max(length)>=np.min(h): reasons.append("length constraint")
        if np.any(raw>=s["kappaM_max"]): reasons.append("viscosity cap")
        physical=np.maximum(s["kappaM_min"],raw)
        Pr=np.clip(6.6*N/np.maximum(friction/physical,1e-12),1,10)
        active=raw[:-1]>s["kappaM_min"]*(1+1e-12)+1e-11
        interior=(Pr[:-1]>1+1e-8)&(Pr[:-1]<10-1e-8)
        out.update(unclamped_active_nodes=np.flatnonzero(active&interior).tolist())
    out.update(old_domain=not reasons,reason=reasons)
    return out

try:
    checked(SPEC["producer"])
    checked(SPEC["original_selector"])
    original=load(SPEC["original_admission"])
    s=load(SPEC["historical_parent"])["response_settings"]
    selection=original["selected"]
    keys=("kbot","xt","yt","tau","taum1","tke","Nsqr","eke","K_diss_v","eke_diss_iw","dzt","maskU","maskV")
    with np.load(checked(SPEC["state"]),allow_pickle=False) as z:
        a={key:z[key] for key in keys}
    old,current=int(a["taum1"]),int(a["tau"])
    seeds=[]
    for i in range(2,a["kbot"].shape[0]-2):
        for j in range(2,a["kbot"].shape[1]-2):
            case=describe(i,j,old)
            if case["old_domain"] and case["unclamped_active_nodes"]:
                seeds.append((i,j))
    check(len(seeds)==original["counts"]["unclamped_active"],"reproduce frozen active/unclamped candidates")
    check(tuple(selection["native_index"]) in seeds,"original selected profile retained")
    r["seeds"]=[]
    r["eligible_pairs"]=[]
    for i,j in seeds:
        seed=describe(i,j,current)
        seed["candidate_neighbors"]=[]
        r["seeds"].append(seed)
        for ii,jj,field,fi,fj in ((i-1,j,"maskU",i-1,j),(i+1,j,"maskU",i,j),
                                  (i,j-1,"maskV",i,j-1),(i,j+1,"maskV",i,j)):
            if not (2<=ii<a["kbot"].shape[0]-2 and 2<=jj<a["kbot"].shape[1]-2):
                continue
            other=describe(ii,jj,current)
            wet=a[field][fi,fj]
            other["wet_common_interfaces"]=int(np.count_nonzero(wet[:-1]&wet[1:]))
            seed["candidate_neighbors"].append(other)
            if (seed["old_domain"] and seed.get("unclamped_active_nodes") and other["old_domain"]
                and other["wet_common_interfaces"]>0):
                r["eligible_pairs"].append(dict(seed=[i,j],neighbor=[ii,jj],
                                                 common_interfaces=other["wet_common_interfaces"]))
    r.update(status="verified",neighbor_admission_verified=True,
             scope="Frozen admission criteria on the existing archive. Eligible pairs are input candidates only. A rejected neighbor is preserved without seeding, clipping or replacing the selected-column test.")
except Exception:
    r.update(status="failed",error=traceback.format_exc())
finally:
    r.update(producer=ref(Path(__file__)),specification=ref(SP))
    save()
print(json.dumps({k:r.get(k) for k in ("status","neighbor_admission_verified","eligible_pairs","seeds","error")}))
if r["status"]!="verified":
    raise SystemExit(1)
