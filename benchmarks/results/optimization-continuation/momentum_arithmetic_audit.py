"""Compare saved hydrostatic and velocity arithmetic with extended precision."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np

root = Path(__file__).resolve().parent
output = root / "momentum-arithmetic-audit.json"
assert not output.exists()
parent = root / "consistent-tke-pressure-fixed-long-gpu/result.json"
prior = json.loads(parent.read_text())
settings = prior["response_settings"]
assert not settings["enable_partial_cells"]
started = time.perf_counter()
references, measurements = [], []
needed = ("rho", "p_hydro", "du", "dv", "du_mix", "dv_mix", "u", "v", "psi", "maskT", "maskU", "maskV",
          "dzw", "dzt", "dxu", "dxt", "dyu", "dyt", "cost", "cosu", "hur", "hvr", "tau", "taum1", "taup1", "line_psin")
selected = [("native-840", next(row for row in prior["prior_pass_snapshots"] if row["case"] == "base")),
            ("native-960", next(row for row in prior["state_snapshots"] if row["case"] == "base"))]
growth = json.loads((root / "consistent-tke-pressure-fixed-column-growth/result.json").read_text())
selected += [(f"transition-{row['day']}", row) for row in growth["snapshots"] if row["case"] == "base"]
for folder in ("consistent-tke-roundoff-segment-probe", "pressure-lu-roundoff-segment"):
    report_path = root / folder / "result.json"
    report = json.loads(report_path.read_text())
    references.append(dict(path=str(report_path), sha256=hashlib.sha256(report_path.read_bytes()).hexdigest()))
    selected += [(folder+"-"+row["case"], row["snapshot"]) for row in report["measurements"] if row["case"] in ("repeat", "single_up", "single_down")]


def pressure(rho, state, dtype):
    rho = rho.astype(dtype)
    dzw = state["dzw"].astype(dtype)
    mask = state["maskT"]
    grav, rho0 = dtype(settings["grav"]), dtype(settings["rho_0"])
    result = np.zeros(rho.shape, dtype=dtype)
    result[..., -1] = 0.5 * rho[..., -1] * grav / rho0 * dzw[-1] * mask[..., -1]
    for k in range(rho.shape[-1]-2, -1, -1):
        result[..., k] = mask[..., k] * (result[..., k+1] + 0.5*dzw[k]*grav/rho0*(rho[..., k+1]+rho[..., k]))
    return result


def gradients(p, state, dtype):
    p = p.astype(dtype)
    gx = -(p[3:-1, 2:-2]-p[2:-2, 2:-2]) / (state["cost"][None, 2:-2, None].astype(dtype)*state["dxu"][2:-2, None, None].astype(dtype))
    gy = -(p[2:-2, 3:-1]-p[2:-2, 2:-2]) / state["dyu"][None, 2:-2, None].astype(dtype)
    return gx*state["maskU"][2:-2, 2:-2], gy*state["maskV"][2:-2, 2:-2]


def density_difference_gradients(rho, state, dtype):
    rho = rho.astype(dtype)
    differences = (rho[3:-1, 2:-2]-rho[2:-2, 2:-2], rho[2:-2, 3:-1]-rho[2:-2, 2:-2])
    outputs = []
    for index, difference in enumerate(differences):
        accumulated = np.zeros(difference.shape, dtype=dtype)
        grav, rho0 = dtype(settings["grav"]), dtype(settings["rho_0"])
        dzw = state["dzw"].astype(dtype)
        accumulated[..., -1] = 0.5*difference[..., -1]*grav/rho0*dzw[-1]
        for k in range(rho.shape[-1]-2, -1, -1):
            accumulated[..., k] = accumulated[..., k+1] + 0.5*dzw[k]*grav/rho0*(difference[..., k+1]+difference[..., k])
        if index == 0:
            result = -accumulated / (state["cost"][None, 2:-2, None].astype(dtype)*state["dxu"][2:-2, None, None].astype(dtype))
            result *= state["maskU"][2:-2, 2:-2]
        else:
            result = -accumulated / state["dyu"][None, 2:-2, None].astype(dtype)
            result *= state["maskV"][2:-2, 2:-2]
        outputs.append(result)
    return outputs


def velocity(state, component, dtype):
    old, older, new = int(state["taum1"]), int(state["taup1"]), int(state["tau"])
    mask = state["mask"+component.upper()]
    inverse_depth = state["hur" if component == "u" else "hvr"].astype(dtype)
    current = state[component][..., old].astype(dtype)
    tendencies = state["d"+component].astype(dtype)
    result = current + dtype(settings["dt_mom"])*(state["d"+component+"_mix"].astype(dtype)
              + (dtype(1.5)+dtype(settings["AB_eps"]))*tendencies[..., old]
              - (dtype(0.5)+dtype(settings["AB_eps"]))*tendencies[..., older])*mask
    mean = np.sum(result*mask*state["dzt"].astype(dtype), axis=2, dtype=dtype)
    result -= mean[..., None]*mask*inverse_depth[..., None]
    psi = state["psi"][..., new].astype(dtype)
    if component == "u":
        correction = -(psi[2:-2, 2:-2]-psi[2:-2, 1:-3]) / state["dyt"][None, 2:-2].astype(dtype)
    else:
        correction = (psi[2:-2, 2:-2]-psi[1:-3, 2:-2]) / (state["cosu"][None, 2:-2].astype(dtype)*state["dxt"][2:-2, None].astype(dtype))
    result[2:-2, 2:-2] += mask[2:-2, 2:-2]*correction[..., None]*inverse_depth[2:-2, 2:-2, None]
    return result[2:-2, 2:-2]


for label, reference in selected:
    path = Path(reference["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["sha256"]
    with np.load(path) as data:
        state = {name:data[name] for name in needed}
    old = int(state["taum1"])
    rho = state["rho"][..., old]
    p64, p128 = pressure(rho, state, np.float64), pressure(rho, state, np.longdouble)
    np.testing.assert_allclose(state["p_hydro"], p128, rtol=1e-13, atol=1e-11)
    native_gradient = gradients(state["p_hydro"], state, np.float64)
    reference_gradient = gradients(p128, state, np.longdouble)
    direct64 = density_difference_gradients(rho, state, np.float64)
    direct128 = density_difference_gradients(rho, state, np.longdouble)
    row = dict(case=label, state=reference, pressure_error_max=float(np.max(abs(state["p_hydro"]-p128))),
               island_system_condition=float(np.linalg.cond(state["line_psin"][1:,1:])), gradients={}, velocities={})
    for index, component in enumerate(("u", "v")):
        np.testing.assert_allclose(direct128[index], reference_gradient[index], rtol=1e-13, atol=1e-20)
        error = native_gradient[index]-reference_gradient[index]
        stable_error = direct64[index]-reference_gradient[index]
        row["gradients"][component] = dict(native_error_norm=float(np.linalg.norm(error)), native_error_max=float(np.max(abs(error))),
                                            density_difference_error_norm=float(np.linalg.norm(stable_error)),
                                            density_difference_error_max=float(np.max(abs(stable_error))))
        v64, v128 = velocity(state, component, np.float64), velocity(state, component, np.longdouble)
        actual = state[component][2:-2, 2:-2, :, int(state["tau"])]
        np.testing.assert_allclose(actual, v64, rtol=1e-11, atol=1e-12)
        row["velocities"][component] = dict(native_reconstruction_error_max=float(np.max(abs(actual-v64))),
                                             extended_precision_error_norm=float(np.linalg.norm(actual-v128)),
                                             extended_precision_error_max=float(np.max(abs(actual-v128))))
    measurements.append(row)
report = dict(status="measured", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
              reports=references, measurements=measurements, ocean_steps=0, seconds=time.perf_counter()-started,
              scope="Independent reconstruction from saved old-slot density and tendency histories. Compare native hydrostatic "
              "pressure gradients and velocity updates with extended precision. A pairwise density-difference integration "
              "is mathematically identical on wet full-cell faces; its arithmetic error is measured separately. This does "
              "not attribute accumulated response error or adopt a reformulated numerical kernel.")
output.write_text(json.dumps(report, indent=2)+"\n")
print(json.dumps(dict(status=report["status"], states=len(measurements), measurements=measurements[:2], seconds=report["seconds"])))
