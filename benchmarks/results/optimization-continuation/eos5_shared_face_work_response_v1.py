"""Measure the first-interval work sensitivity transmitted through one shared face."""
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
STEM = "eos5-shared-face-work-response-v1"
SP = B / (STEM + "-specification.json")
SPEC = json.loads(SP.read_text())
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
start = time.perf_counter()
L = np.longdouble
EPS = L(np.finfo(float).eps)
report = dict(status="running", checks=[], trials={}, native_face_solves=0, directional_products=0, new_roots=0)


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(info):
    assert ref(info["path"]) == info, info["path"]
    return Path(info["path"])


def load(info):
    return json.loads(checked(info).read_text())


def arrays(info):
    with np.load(checked(info), allow_pickle=False) as z:
        return dict(z)


def save():
    report["seconds"] = time.perf_counter() - start
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(value, description):
    report["checks"].append(dict(description=description, passed=bool(value)))
    save()
    assert value, description


try:
    checked(SPEC["producer"])
    for info in SPEC["sources"]:
        checked(info)
    config = checked(SPEC["configuration"])
    configure = next(x for x in ast.parse(config.read_text()).body if isinstance(x, ast.FunctionDef) and x.name == "configure")
    exec(compile(ast.Module(body=[configure], type_ignores=[]), str(config), "exec"), globals())
    configure("cpu")
    import jax
    import jax.numpy as jnp
    from veros.core.operators import solve_tridiagonal_jax

    sys.path.insert(0, SPEC["mpmath_path"])
    import mpmath as mp
    from eos5_column_reference_v2 import exact

    mp.mp.dps = 80
    stage = load(SPEC["first_stage"])
    check(stage["shared_face_work_verified"], "verified work allocation used as the physical baseline")
    west, east = stage["columns"]
    w, e = arrays(west["handoff"]), arrays(east["handoff"])
    x, y = west["index"]
    check(east["index"] == [x + 1, y], "unchanged wet zonal face")
    base = next(f for f in stage["face_ledger"] if f["shared"])
    settings = load(SPEC["historical_parent"])["response_settings"]
    with np.load(checked(SPEC["archive"]), allow_pickle=False) as a:
        tau = int(a["tau"])
        k = int(a["kbot"][x + 1, y]) - 1
        offset = k - int(a["kbot"][x, y]) + 1
        wet = a["maskU"][x, y]
        check(np.array_equal(wet, np.arange(len(wet)) >= k) and len(wet[k:]) == 10,
              "nine shared active interfaces at the retained phase")
        u = a["u"][x, y, k:, tau]
        area_u = a["area_u"][x, y]
        map_east = a["dxu"][x] / (2 * a["dxt"][x + 1])
    h, d = e["h"], e["d"][:-1]
    dt = SPEC["momentum_seconds"]
    rho = settings["rho_0"]
    c_k = settings["c_k"]
    floor = settings["kappaM_min"]
    cap = settings["kappaM_max"]
    energy = w["energy"][offset:]
    stability = w["N"][offset:]
    mu_east = e["incoming_viscosity"][:-1]
    check(abs(L(map_east)*L(e["area"]) - L(area_u)/2) <= 500*EPS*L(area_u),
          "eastern budget uses the physical half-face measure")
    report["east_map_weight"] = float(map_east)
    check(np.all(np.isfinite(energy / stability)),
          "finite incoming coefficients")
    for beta in (0., .001, -.001, .0003, -.0003):
        E = energy * np.exp(beta)
        length = np.sqrt(2 * E / stability)
        raw = c_k * E * np.sqrt(2 / stability)
        check(np.all(length>settings["mxl_min"]) and np.max(length)<np.min(w["h"])
              and np.all(raw<cap), "free length and uncapped in the original signed range")
        check(np.array_equal(raw[:-1] > floor,
                             (c_k * energy * np.sqrt(2 / stability))[:-1] > floor),
              "unchanged viscosity floor branch in the signed range")

    def work(beta):
        trial_energy = jnp.asarray(energy[:-1]) * jnp.exp(beta)
        viscosity_west = jnp.maximum(floor, c_k * trial_energy * jnp.sqrt(2 / jnp.asarray(stability[:-1])))
        face_viscosity = (viscosity_west + mu_east) / 2
        conductance = face_viscosity / d
        lower = -dt * conductance / h[1:]
        upper = -dt * conductance / h[:-1]
        diagonal = jnp.ones_like(jnp.asarray(u)).at[:-1].add(-upper).at[1:].add(-lower)
        rhs_flux = dt * conductance * jnp.diff(jnp.asarray(u))
        rhs = jnp.zeros_like(diagonal).at[:-1].add(rhs_flux / h[:-1]).at[1:].add(-rhs_flux / h[1:])
        a = jnp.concatenate((jnp.zeros(1, dtype=diagonal.dtype), lower))[None, None, :]
        b = diagonal[None, None, :]
        c = jnp.concatenate((upper, jnp.zeros(1, dtype=diagonal.dtype)))[None, None, :]
        mask = jnp.ones_like(b, dtype=bool)
        edge = jnp.zeros_like(mask).at[..., 0].set(True)
        increment = solve_tridiagonal_jax(a, b, c, rhs[None, None, :], mask, edge)[0, 0]
        shear_before = jnp.diff(jnp.asarray(u)) / d
        shear_after = shear_before + jnp.diff(increment) / d
        power = face_viscosity * shear_after * ((shear_before + shear_after) / 2)
        eastern_rate = jnp.concatenate((map_east * power, jnp.zeros(1, dtype=diagonal.dtype)))
        east_work = jnp.vdot(jnp.asarray(rho * e["area"] * e["width"] * dt), eastern_rate)
        return dict(east_work_J=east_work, east_rate=eastern_rate, increment=increment, viscosity=face_viscosity)

    zero = jnp.float64(0)
    value, derivative = jax.jit(lambda q: jax.jvp(work, (q,), (jnp.ones_like(q),)))(zero)
    report["native_face_solves"] += 1
    report["directional_products"] += 1
    value, derivative = ({k: np.asarray(v) for k, v in block.items()} for block in (value, derivative))
    check(np.allclose(w["incoming_viscosity"][offset:-1],
                      np.maximum(floor,c_k*energy[:-1]*np.sqrt(2/stability[:-1])),
                      rtol=1e-12, atol=1e-16), "matches archived native applied viscosity")
    check(abs(L(value["east_work_J"]) - L(base["owners"][1]["allocated_loss_J"])) <=
          L(.01), "native baseline recovers the retained eastern work")

    n = len(u)
    norm = rho * area_u
    E = [exact(x) for x in energy[:-1]]
    N = [exact(x) for x in stability[:-1]]
    raw = [exact(c_k)*E[j]*mp.sqrt(2/N[j]) for j in range(n-1)]
    mu = [(max(q, exact(floor)) + exact(v))/2 for q,v in zip(raw,mu_east)]
    dmu = [q/2 if q>exact(floor) else mp.mpf(0) for q in raw]
    matrix, tangent = mp.eye(n), mp.matrix(n,n)
    for j in range(n-1):
        for target, coefficient in ((matrix,mu[j]),(tangent,dmu[j])):
            f=exact(dt)*coefficient/exact(d[j])
            a,b=f/exact(h[j]),f/exact(h[j+1])
            target[j,j]+=a
            target[j,j+1]-=a
            target[j+1,j]-=b
            target[j+1,j+1]+=b
    old_u=mp.matrix(list(map(exact,u)))
    new_u=mp.lu_solve(matrix,old_u)
    du=mp.lu_solve(matrix,-tangent*new_u)
    east_slope=-exact(rho)*exact(area_u)*sum(exact(h[j])*new_u[j]*du[j] for j in range(n))/2
    rate_slope=[]
    for j in range(n-1):
        before=(old_u[j+1]-old_u[j])/exact(d[j])
        after=(new_u[j+1]-new_u[j])/exact(d[j])
        after_t=(du[j+1]-du[j])/exact(d[j])
        midpoint=(before+after)/2
        rate_slope.append(exact(map_east)*(dmu[j]*after*midpoint +
                          mu[j]*after_t*(midpoint+after/2)))
    rate_slope.append(mp.mpf(0))
    check(abs(exact(derivative["east_work_J"])-east_slope)<=mp.mpf(".01"),
          "independent 80-digit kinetic work variation")
    check(all(abs(exact(x)-y)<=mp.mpf("1e-16")+mp.mpf("1e-11")*abs(y)
              for x,y in zip(derivative["east_rate"],rate_slope)),
          "independent differentiated interface power")

    primal = jax.jit(work)
    reference_scale = np.sum(L(rho)*L(area_u)*h.astype(L)*u.astype(L)**2)
    test = {0.:value}
    for beta in (.001,-.001,.0003,-.0003):
        test[beta] = block = {k:np.asarray(v) for k,v in primal(jnp.float64(beta)).items()}
        report["native_face_solves"] += 1
    directions = (0., .001,-.001,.0003,-.0003)
    for beta in directions:
        block=test[beta]
        delta=block["increment"].astype(L)
        removed=-L(rho)*L(area_u)*np.sum(h.astype(L)*delta*(2*u.astype(L)+delta))/2
        check(abs(L(block["east_work_J"])-removed/2)<=500*EPS*reference_scale,
              f"resolved work credited once at beta={beta}")
        report["trials"][str(beta)]=dict(work_J=float(block["east_work_J"]))
    native_base=L(value["east_work_J"])
    slope=L(derivative["east_work_J"])
    roundoff=500*EPS*abs(native_base)
    allowed=lambda target: L("1e-8")+L(".002")*abs(target)
    for radius in (.001,.0003):
        estimate=(L(test[radius]["east_work_J"])-L(test[-radius]["east_work_J"]))/(2*L(radius))
        check(abs(estimate-slope)<=allowed(slope),f"original centered work difference {radius}")
    predictions=[]
    orders=[]
    for sign in (1,-1):
        rem=[]
        for radius in (.001,.0003):
            beta=sign*radius
            predicted=L(beta)*slope
            actual=L(test[beta]["east_work_J"])-native_base
            check(abs(predicted)>L(".01"),f"work response resolved at beta={beta}")
            error=abs(actual-predicted)/abs(predicted)
            rem.append(abs(actual-predicted))
            check(error<=L(".1"),f"original useful prediction error at beta={beta}")
            predictions.append(dict(beta=beta,predicted_J=float(predicted),actual_J=float(actual),
                                    relative_error=float(error)))
        check(min(rem)>roundoff,"both Taylor remainders numerically resolved")
        order=float(np.log(rem[0]/rem[1])/np.log(L(.001)/L(.0003)))
        check(order>=1.8,"original signed Taylor order")
        orders.append(order)
    path=OUT/"eastern-work-response.npz"
    np.savez_compressed(path,beta=np.asarray(directions),
                        eastern_rates=np.stack([test[b]["east_rate"] for b in directions]),
                        rate_derivative=derivative["east_rate"],work_derivative=derivative["east_work_J"])
    check(report["native_face_solves"]==5 and report["directional_products"]==1 and report["new_roots"]==0,
          "bounded work response")
    report.update(status="verified",east_face_work_response_verified=True,inputs=SPEC["first_stage"],
                  output=ref(path),native_work_slope_J=float(slope),reference_work_slope_J=float(east_slope),
                  predictions=predictions,Taylor_orders=orders,
                  scope="First staggered momentum stage with only western incoming TKE changed. The eastern work response reaches its tracer cell through the shared face.")
except Exception:
    report.update(status="failed",error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__),specification=ref(SP))
    save()
print(json.dumps({k:report.get(k) for k in ("status","native_work_slope_J","predictions","Taylor_orders","error")}))
if report["status"]!="verified":
    raise SystemExit(1)
