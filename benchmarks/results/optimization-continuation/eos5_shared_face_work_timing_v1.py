"""Test the timing of a fixed energy credit in the eastern turbulence calculation."""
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
B = Path(__file__).resolve().parent
STEM = "eos5-shared-face-work-timing-v1"
SP = B / (STEM + "-specification.json")
SPEC = json.loads(SP.read_text())
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
start = time.perf_counter()
L = np.longdouble
EPS = L(np.finfo(float).eps)
report = dict(status="running", checks=[], cases={}, native_conditionals=0, independent_ODEs=0, new_roots=0)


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


try:
    checked(SPEC["producer"])
    for dep in SPEC["sources"]:
        checked(dep)
    sys.path.insert(0, SPEC["worktree"])
    config = checked(SPEC["configuration"])
    fn = next(n for n in ast.parse(config.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "configure")
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(config), "exec"), globals())
    configure("cpu")
    import jax
    import jax.numpy as jnp
    from eos5_jax_preceding_shear_events_v2 import integrate
    from eos5_preceding_shear_ode_v1 import integrate as full_law

    original = load(SPEC["candidate_result"])
    fine = load(SPEC["refinement"])
    check(original["stage"] == "matched-time-accuracy" and original["physical_roots"] == 4
          and not original["cases"]["0.001"]["response_passed"], "verified averaged-work response failure")
    compiled = jax.jit(integrate)
    for beta in ("0.0","0.001"):
        corrected = original["cases"][beta]
        base = arrays(corrected["east_physical"]["accepted"])
        mixed = load(corrected["runs"][1]["result"])
        east = next(c for c in mixed["columns"] if c["index"] == [30,5])
        host = arrays(east["host"])
        momentum = load(corrected["runs"][0]["result"])
        area = arrays(momentum["columns"][1]["handoff"])["area"]
        waves = []
        for slot in (0,2):
            observed = load(fine["cases"][beta]["runs"][slot]["result"])
            waves.append(arrays(observed["columns"][1]["handoff"])["friction_rate"].astype(L))
        raw = np.stack(waves)
        total = np.sum(raw,axis=0)
        fractions = np.divide(raw[0],total,out=np.full_like(total,.5),where=total>0)
        target = host["friction_rate"].astype(L)
        schedule = np.asarray(np.stack((2*fractions*target,2*(1-fractions)*target)),dtype=float)
        check(np.all(schedule>=0) and np.all(abs(np.mean(schedule.astype(L),axis=0)-target)<=500*EPS*target),
              "nonnegative timing schedule with the original layer credits")
        N,Q,M = (base[k] for k in ("N","Q","M"))
        ratio = host["dt_tracer"]/host["dt_mom"]
        h = host["h"]
        check(np.all(M==0) and np.all(N>0),"same prepared tracer and transport physics")
        dt = 450.
        moments = []
        energy = host["energy"]
        report["cases"][beta] = case = dict(halves=[],original_work_J=corrected["east_physical"]["mixing_work_J"])
        for j,part in enumerate(schedule):
            source = part + host["eke_rate"]
            f = min(1.,np.min(source[:-1]/(ratio*host["bg"][:-1]*N[:-1])))
            if f<1:
                f *= 1-8*np.finfo(float).eps
            support=source[:-1].astype(L)-L(ratio)*L(f)*host["bg"][:-1].astype(L)*N[:-1].astype(L)
            check(np.all(support>=0), "each half-step background is physically funded")
            args=(N,Q,M,host["bg"],f,ratio,energy,host["preceding_shear"],h,source,dt,
                  host["ck"],host["ce"],host["mxl_min"],host["mu_floor"],host["mu_max"])
            event={k:np.asarray(v) for k,v in compiled(*(jnp.asarray(x) for x in args)).items()}
            report["native_conditionals"] += 1
            check(int(event["status"])==0 and bool(event["continuous_branch_certified"]) and np.all(event["end"]>0),
                  "positive staged event trajectory")
            compare_host=dict(host,energy=energy,eke_rate=source,dt_mom=np.asarray(dt),
                              dt_tracer=host["dt_tracer"]/2)
            compare_out=dict(base,fraction=np.asarray(f))
            for method in ("DOP853","RK45"):
                truth,stats=full_law(compare_host,compare_out,method,6000,lagged_shear=host["preceding_shear"])
                report["independent_ODEs"]+=1
                for key,value in truth.items():
                    check(np.all(abs(event[key].astype(L)-value.astype(L))<=
                              L("1e-16")+L("1e-11")*abs(value.astype(L))),
                          f"original independent {method} {key}")
                scale = L(host["rho0"])*L(area)*host["width"].astype(L)*N.astype(L)*L(host["dt_tracer"])/2
                check(abs(np.dot(scale,event["mean_kh"].astype(L)-truth["mean_kh"].astype(L)))<=L(".01"),
                      "independent moment work precision")
            moments.append(event["mean_kh"].astype(L))
            energy=event["end"]
            path=OUT/f"east-{beta}-half-{j+1}.npz"
            np.savez_compressed(path,source=source,fraction=np.asarray(f),**{k:v for k,v in event.items() if k!="fraction"})
            case["halves"].append(ref(path))
            save()
        work=L(host["rho0"])*L(area)*np.sum(host["width"].astype(L)*N.astype(L)*(moments[0]+moments[1]))*L(host["dt_tracer"])/2
        case["conditional_work_J"]=float(work)
    before=original["cases"]["0.001"]["predicted_mixing_effect_J"]
    fine_effect=original["cases"]["0.001"]["fine_effect_J"]
    scheduled=L(report["cases"]["0.001"]["conditional_work_J"])-L(report["cases"]["0.0"]["conditional_work_J"])
    improvement=1-abs(scheduled-L(fine_effect))/abs(L(before)-L(fine_effect))
    check(report["native_conditionals"]==4 and report["independent_ODEs"]==8 and report["new_roots"]==0,
          "bounded fixed-mean timing diagnostic")
    report.update(status="verified",source_timing_diagnostic_verified=True,
                  original_uniform_effect_J=before,reference_refined_effect_J=fine_effect,
                  conditional_scheduled_effect_J=float(scheduled),fraction_missing_response_recovered=float(improvement),
                  timing_dominant=bool(improvement>.5),
                  scope="Controlled change in timing only, with fixed accepted full-step tracer increments, stratification and transport. Conditional moments do not constitute a new physical root.")
except Exception:
    report.update(status="failed",error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__),specification=ref(SP))
    save()
print(json.dumps({k:report.get(k) for k in (
    "status","conditional_scheduled_effect_J","fraction_missing_response_recovered","timing_dominant","error")}))
if report["status"]!="verified":
    raise SystemExit(1)
