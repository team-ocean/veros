"""Verify bilateral first-half momentum work and its input derivative."""
from pathlib import Path
import ast
import hashlib
import json
import os
import sys
import time
import traceback
import numpy as np

os.environ["JAX_PLATFORMS"] = "cpu"
B=Path(__file__).resolve().parent
STEM="eos5-shared-early-work-tangent-v1"
SP=B/(STEM+"-specification.json")
OUT=B/(STEM+"-cpu")
OUT.mkdir(exist_ok=False)
SPEC=json.loads(SP.read_text())
start=time.perf_counter()
L=np.longdouble
EPS=L(np.finfo(float).eps)
report=dict(status="running",checks=[],directional_products=0,native_face_groups=0,
            independent_systems=0,physical_roots=0)


def ref(q):
    q=Path(q)
    return dict(path=str(q),sha256=hashlib.sha256(q.read_bytes()).hexdigest())


def checked(v):
    assert ref(v["path"])==v,v["path"]
    return Path(v["path"])


def load(v):
    return json.loads(checked(v).read_text())


def arrays(v):
    with np.load(checked(v),allow_pickle=False) as z:
        return dict(z)


def save():
    report["seconds"]=time.perf_counter()-start
    (OUT/"result.json").write_text(json.dumps(report,indent=2)+"\n")


def check(condition,name):
    report["checks"].append(dict(name=name,passed=bool(condition)))
    save()
    assert condition,name


try:
    checked(SPEC["producer"])
    for v in SPEC["sources"]:
        checked(v)
    config=checked(SPEC["configuration"])
    fn=next(n for n in ast.parse(config.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="configure")
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(config),"exec"),globals())
    configure("cpu")
    import jax
    import jax.numpy as jnp
    sys.path.insert(0,SPEC["mpmath_path"])
    import mpmath as mp
    from eos5_column_reference_v2 import exact
    from eos5_shared_face_linear_momentum_v1 import allocate_face_power
    mp.mp.dps=80
    case=load(SPEC["bilateral"])
    first=load(SPEC["initial_stage"])
    check(case["bilateral_scheduled_energy_verified"] and first["shared_face_work_verified"],
          "unchanged bilateral carry and half-step source evidence")
    columns=[arrays(c["handoff"]) for c in first["columns"]]
    indices=[tuple(c["index"]) for c in first["columns"]]
    settings=load(SPEC["historical_parent"])["response_settings"]
    dt=450.
    rho=settings["rho_0"]
    floor,cap=settings["kappaM_min"],settings["kappaM_max"]
    data=arrays(SPEC["archive"])
    tau=int(data["tau"])
    h_full,d_full=data["dzt"],data["dzw"]
    bottoms=[int(data["kbot"][x,y])-1 for x,y in indices]
    check(settings["tke_mxl_choice"]==2 and not settings["enable_partial_cells"],
          "archived complete wet-cell viscosity law")
    squared=np.sqrt(np.maximum(0.,data["tke"][...,tau]))
    length=np.sqrt(2.)*squared/np.sqrt(np.maximum(1e-12,data["Nsqr"][...,tau]))*data["maskW"]
    for k in range(len(h_full)-2,-1,-1):
        length[...,k]=np.minimum(length[...,k],length[...,k+1]+h_full[k+1])
    length[...,-1]=np.minimum(length[...,-1],settings["mxl_min"]+h_full[-1])
    for k in range(1,len(h_full)):
        length[...,k]=np.minimum(length[...,k],length[...,k-1]+h_full[k])
    viscosity=np.maximum(floor,np.minimum(cap,settings["c_k"]*np.maximum(length,settings["mxl_min"])*squared))
    for i,(x,y) in enumerate(indices):
        check(np.array_equal(viscosity[x,y,bottoms[i]:],columns[i]["incoming_viscosity"]),
              "exact verified native applied viscosity")
    faces=[]
    geometry={}
    for face in first["face_ledger"]:
        axis=face["axis"]
        x,y=face["index"]
        wet=data["mask"+axis.upper()][x,y]
        if not np.any(wet):
            check(face["loss_J"]==0,"dry face never contributes to the derivative")
            continue
        k=int(np.argmax(wet))
        check(np.all(wet[k:]),"exact wet face geometry")
        points=((x,y),(x+1,y) if axis=="u" else (x,y+1))
        sides=[]
        owners=[]
        for a,b in points:
            index=indices.index((a,b)) if (a,b) in indices else None
            sides.append(dict(column=index,offset=None if index is None else k-bottoms[index],
                              viscosity=viscosity[a,b,k:-1].copy()))
            if index is not None:
                owners.append(dict(column=index,offset=k-bottoms[index],
                                   weight=data["area_"+axis][x,y]/(2*columns[index]["area"])))
        check(len(owners)==len(face["owners"]), "unchanged shared ownership")
        u=data[axis][x,y,k:,tau].copy()
        geometry[f"{axis}-{x}-{y}"]=u
        faces.append(dict(u=u,h=h_full[k:],d=d_full[k:-1],area=data["area_"+axis][x,y],
                          sides=sides,owners=owners,first_work_J=face["loss_J"],key=f"{axis}-{x}-{y}"))
    check(len(faces)==5,"five wet faces and two exact zero dry faces")
    coeff=tuple(c["incoming_viscosity"] for c in columns)
    w=columns[0]
    raw=settings["c_k"]*w["energy"]*np.sqrt(2/w["N"])
    branch=raw>floor
    for beta in (0.,.001,-.001,.0003,-.0003):
        E=w["energy"]*np.exp(beta)
        raw_trial=settings["c_k"]*E*np.sqrt(2/w["N"])
        ell=np.sqrt(2*E/w["N"])
        check(np.all(ell>settings["mxl_min"]) and np.max(ell)<min(w["h"])
              and np.all(raw_trial<cap) and np.array_equal(raw_trial>floor,branch),
              "unchanged free, uncapped and floor branches at original controls")

    weights=tuple(rho*c["area"]*c["width"]*dt for c in columns)
    sizes=tuple(len(c) for c in coeff)
    def early(beta):
        west=jnp.asarray(coeff[0])*jnp.where(branch,jnp.exp(beta),1.)
        return allocate_face_power((west,jnp.asarray(coeff[1])),faces,dt,sizes)
    zero=jnp.float64(0.)
    primal,variation=jax.jit(lambda x:jax.jvp(early,(x,),(jnp.ones_like(x),)))(zero)
    report.update(directional_products=1,native_face_groups=1)
    native_rates=tuple(map(np.asarray,primal[0]))
    native_derivative=tuple(map(np.asarray,variation[0]))
    for i,v in enumerate(native_rates):
        check(np.all(v>=0) and np.allclose(v,columns[i]["friction_rate"],rtol=1e-11,atol=1e-16)
              and abs(np.dot(weights[i].astype(L),v.astype(L)-columns[i]["friction_rate"]))<=L(".01"),
              "half-step momentum replay preserves each layer and integrated work")

    independent=[mp.matrix(n,1) for n in sizes]
    for face,delta in zip(faces,primal[1]):
        east_west=face["sides"]
        averages=[]
        variations=[]
        for j in range(len(face["d"])):
            averages.append(sum(exact(side["viscosity"][j]) for side in east_west)/2)
            variations.append(sum(exact(side["viscosity"][j])/2 for side in east_west
                                  if side["column"]==0 and branch[side["offset"]+j]))
        old=mp.matrix(list(map(exact,face["u"])))
        n=len(old)
        mat,tan=mp.eye(n),mp.matrix(n,n)
        for j in range(n-1):
            for A,k in ((mat,averages[j]),(tan,variations[j])):
                f=exact(dt)*k/exact(face["d"][j])
                a=f/exact(face["h"][j])
                b=f/exact(face["h"][j+1])
                A[j,j]+=a;A[j,j+1]-=a;A[j+1,j]-=b;A[j+1,j+1]+=b
        new=mp.lu_solve(mat,old)
        direction=mp.lu_solve(mat,-tan*new)
        report["independent_systems"]+=1
        volume=exact(rho)*exact(face["area"])
        source=volume*sum(exact(face["h"][j])*(old[j]**2-new[j]**2)/2 for j in range(n))
        roundoff=500*exact(EPS)*volume*sum(exact(face["h"][j])*(old[j]**2+new[j]**2)/2 for j in range(n))
        check(abs(source-exact(face["first_work_J"]))<=roundoff,"independent resolved face kinetic loss")
        for j in range(n-1):
            d=exact(face["d"][j])
            s0=(old[j+1]-old[j])/d
            s1=(new[j+1]-new[j])/d
            derivative=(direction[j+1]-direction[j])/d
            power=variations[j]*s1*(s0+s1)/2 + averages[j]*derivative*(s0/2+s1)
            for own in face["owners"]:
                independent[own["column"]][own["offset"]+j]+=exact(own["weight"])*power
    for i,v in enumerate(native_derivative):
        check(all(abs(exact(a)-b)<=mp.mpf("1e-16")+mp.mpf("1e-11")*abs(b)
                  for a,b in zip(v,independent[i])),"independent layer work derivative")
        check(abs(sum(exact(w)*(exact(a)-b) for w,a,b in zip(weights[i],v,independent[i])))<=mp.mpf(".01"),
              "independent integrated work derivative")

    trials={}
    compiled=jax.jit(early)
    for beta in (.001,-.001,.0003,-.0003):
        rates,increments=compiled(jnp.float64(beta))
        report["native_face_groups"]+=1
        trial=tuple(map(np.asarray,rates))
        work=[]
        for i,v in enumerate(trial):
            check(np.all(v>=0),"nonnegative work for all signed controls")
            work.append(float(np.dot(weights[i].astype(L),(v-native_rates[i]).astype(L))))
        for face,delta in zip(faces,increments):
            check(np.all(np.isfinite(delta)),"finite signed native face velocity")
        if abs(beta)==.001:
            saved=load(SPEC["signed_first_half"][str(beta)])
            for i,v in enumerate(trial):
                expected=arrays(saved["columns"][i]["handoff"])["friction_rate"]
                check(abs(np.dot(weights[i].astype(L),(v-expected).astype(L)))<=L(".01"),
                      "same signed native-stage allocated work")
        trials[beta]=work
    report["first_half_work_slopes_J"]=[float(np.dot(w.astype(L),v.astype(L))) for w,v in zip(weights,native_derivative)]
    report["signed_work_effects_J"]={str(k):v for k,v in trials.items()}
    report["Taylor_orders"]=[]
    for i,slope in enumerate(report["first_half_work_slopes_J"]):
        for radius in (.001,.0003):
            finite=(trials[radius][i]-trials[-radius][i])/(2*radius)
            check(abs(finite-slope)<=1e-8+.002*abs(slope),"original directional finite difference")
        for sign in (1,-1):
            err=[abs(trials[sign*r][i]-sign*r*slope) for r in (.001,.0003)]
            scale=abs(np.dot(weights[i],native_rates[i]))
            check(min(err)>500*EPS*scale,"resolved original Taylor remainder")
            order=float(np.log(err[0]/err[1])/np.log(.001/.0003))
            check(order>=1.8 and all(e<=.1*r*abs(slope) for e,r in zip(err,(.001,.0003))),
                  "original Taylor and finite work prediction")
            report["Taylor_orders"].append(order)
    path=OUT/"early-work-tangent.npz"
    np.savez_compressed(path,west_rate=columns[0]["friction_rate"],east_rate=columns[1]["friction_rate"],
                        west_rate_tangent=native_derivative[0],east_rate_tangent=native_derivative[1])
    check(report["native_face_groups"]==5 and report["directional_products"]==1
          and report["independent_systems"]==5 and report["physical_roots"]==0,
          "bounded early work derivative test")
    report.update(status="verified",early_work_tangent_verified=True,output=ref(path),
                  scope="Actual bilateral early work only. The implicit midpoint and scheduled corrector derivatives remain separate.")
except Exception:
    report.update(status="failed",error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__),specification=ref(SP))
    save()
print(json.dumps({k:report.get(k) for k in ("status","early_work_tangent_verified","first_half_work_slopes_J","error")}))
if report["status"]!="verified":
    raise SystemExit(1)
