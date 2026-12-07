"""Reconstruct scalar differences directly from saved fields at higher precision."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np

root = Path(__file__).resolve().parent
output = root / "consistent-tke-paired-observation-audit.json"
assert not output.exists()
started = time.perf_counter()
parent = root / "consistent-tke-pressure-fixed-long-gpu/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "stopped_derivative_gate"
references = []
needed = ("temp", "v", "B1_gm", "maskT", "maskV", "area_t", "dzt", "zt", "dxt", "cosu", "xt", "yt", "yu", "tau")


def load(record, tangent=False):
    path = Path(record["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
    references.append(record)
    with np.load(path) as data:
        names = list(needed) + (["tangent_temp", "tangent_v", "tangent_B1_gm"] if tangent else [])
        return {name: data[name] for name in names}


base = load(next(row for row in prior["state_snapshots"] if row["case"] == "base"), True)
dtype = np.longdouble
assert np.finfo(dtype).eps < np.finfo(np.float64).eps
longitude = (base["xt"][2:-2] + 180) % 360 - 180
latitude = base["yt"][2:-2]
north = (longitude[:, None] > -80) & (longitude[:, None] < 20) & (latitude[None, :] > 15) & (latitude[None, :] < 65)
atlantic = (longitude > -80) & (longitude < 20)
section = int(np.argmin(abs(base["yu"] - 26)))
width = base["dzt"].astype(dtype)


def upper(mask):
    thickness = width * mask
    top = base["zt"].astype(dtype) + width / 2
    return np.clip(top + 1000, 0, thickness) / np.maximum(thickness, dtype("1e-20"))


heat_weight = (dtype("3991.86795711963") * dtype(str(prior["response_settings"]["rho_0"]))
               * base["area_t"][2:-2, 2:-2, None].astype(dtype) * width
               * base["maskT"][2:-2, 2:-2] * north[..., None] * upper(base["maskT"][2:-2, 2:-2]) / dtype("1e21"))
metric = base["dxt"][2:-2, None].astype(dtype) * dtype(base["cosu"][section])
mask = base["maskV"][2:-2, section]
eulerian_weight = -metric * width * mask * (1-upper(mask)) * atlantic[:, None] / dtype("1e6")
gm_weight = -metric * mask * (1-upper(mask)) * atlantic[:, None] / dtype("1e6")


def fields(state, tangent=False):
    tau = int(state["tau"])
    prefix = "tangent_" if tangent else ""
    return (state[prefix+"temp"][2:-2, 2:-2, :, tau].astype(dtype),
            state[prefix+"v"][2:-2, section, :, tau].astype(dtype),
            state[prefix+"B1_gm"][2:-2, section].astype(dtype))


def project(values):
    temperature, velocity, streamfunction = values
    gm_flux = np.concatenate((streamfunction[:, :1], np.diff(streamfunction, axis=-1)), axis=-1)
    heat = np.sum(heat_weight * temperature, dtype=dtype)
    eulerian = np.sum(eulerian_weight * velocity, dtype=dtype)
    gm = np.sum(gm_weight * gm_flux, dtype=dtype)
    return dict(heat=heat, amoc=eulerian+gm, eulerian=eulerian, gm=gm)


value = project(fields(base))
product = project(fields(base, True))
target = prior["measurements"][-1]
for name in ("heat", "amoc"):
    np.testing.assert_allclose(float(value[name]), target[name+"_value"], rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(float(product[name]), target[name+"_jvp"], rtol=1e-10, atol=1e-8)
measurements = []
for folder in ("consistent-tke-pressure-fixed-long-gpu", "consistent-tke-pressure-fixed-finer-gpu", "consistent-tke-pressure-fixed-finer-small-gpu"):
    report_path = root / folder / "result.json"
    report = json.loads(report_path.read_text())
    if folder.endswith("long-gpu"):
        groups = [(sample["epsilon"], next(row for row in report["state_snapshots"] if row["case"] == f"plus-{index}"),
                   next(row for row in report["state_snapshots"] if row["case"] == f"minus-{index}"))
                  for index, sample in enumerate(target["finite_differences"])]
    else:
        groups = [(sample["epsilon"], next(row for row in report["snapshots"] if row["case"] == "plus" and row["epsilon"] == sample["epsilon"]),
                   next(row for row in report["snapshots"] if row["case"] == "minus" and row["epsilon"] == sample["epsilon"]))
                  for sample in report["measurements"]]
    for epsilon, plus, minus in groups:
        positive, negative = fields(load(plus)), fields(load(minus))
        differences = tuple((a-b)/(2*dtype(str(epsilon))) for a, b in zip(positive, negative))
        projected = project(differences)
        row = dict(epsilon=epsilon, **{name: float(item) for name, item in projected.items()})
        for name in ("heat", "amoc"):
            row[name+"_ad"] = float(product[name])
            row[name+"_passed"] = bool(np.isclose(row[name], row[name+"_ad"], rtol=2e-3, atol=1e-8))
        measurements.append(row)
report = dict(
    status="measured", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    snapshots=references, longdouble_epsilon=float(np.finfo(dtype).eps),
    reconstructed_value={name:float(item) for name,item in value.items()},
    reconstructed_product={name:float(item) for name,item in product.items()}, measurements=measurements,
    ocean_steps=0, seconds=time.perf_counter()-started,
    scope="Independent fixed full-cell geometry reconstruction of heat and Eulerian-plus-GM overturning. "
    "Project saved paired field differences using extended-precision weights and summation rather "
    "than subtracting independently accumulated scalars. Check primal and tangent reconstruction "
    "against the native report. Does not change the scientific observable or validate new trajectories.",
)
output.write_text(json.dumps(report, indent=2)+"\n")
print(json.dumps(dict(status=report["status"], product=report["reconstructed_product"], measurements=measurements, seconds=report["seconds"])))
