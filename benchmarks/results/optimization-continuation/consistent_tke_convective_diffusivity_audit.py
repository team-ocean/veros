"""Reconstruct the localized convective diffusivity and its native derivative."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np

root = Path(__file__).resolve().parent
parent = root / "consistent-tke-pressure-fixed-column-growth/result.json"
growth = json.loads(parent.read_text())
assert growth["status"] == "measured" and growth["trigger_day"] == 847
annual_path = root / "consistent-tke-pressure-fixed-annual-gpu/result.json"
annual = json.loads(annual_path.read_text())
settings = annual["response_settings"]
started = time.perf_counter()
output = root / "consistent-tke-convective-diffusivity-audit.json"
assert not output.exists()
references = []


def load(day, label):
    row = next(item for item in growth["snapshots"] if item["day"] == day and item["case"] == label)
    path = Path(row["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    references.append(row)
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


before = {label: load(846, label) for label in ("base", "plus", "minus")}
after = {label: load(847, label) for label in ("base", "plus", "minus")}
i, j, k = 74, 14, 11


def mixing_length(energy, buoyancy, data):
    length = np.sqrt(2 * np.maximum(energy, 0)) / np.sqrt(np.maximum(1e-12, buoyancy)) * data["maskW"][i, j]
    nz = len(length)
    for level in range(nz - 2, -1, -1):
        length[level] = min(length[level], length[level + 1] + data["dzt"][level + 1])
    length[-1] = min(length[-1], settings["mxl_min"] + data["dzt"][-1])
    for level in range(1, nz):
        length[level] = min(length[level], length[level - 1] + data["dzt"][level])
    return np.maximum(length, settings["mxl_min"])


samples = []
for label in before:
    old, new = before[label], after[label]
    tau = int(old["tau"])
    energy, buoyancy = old["tke"][i, j, :, tau], old["Nsqr"][i, j, :, tau]
    length = mixing_length(energy, buoyancy, old)
    np.testing.assert_allclose(length, new["mxl"][i, j], rtol=1e-13, atol=1e-14)
    assert buoyancy[k] < 0 and new["Prandtlnumber"][i, j, k] == 1
    assert length[k] == 100.0
    coefficient = settings["c_k"] * length[k]
    viscosity = coefficient * np.sqrt(energy[k])
    assert settings["kappaM_min"] < viscosity < settings["kappaM_max"]
    np.testing.assert_allclose(viscosity, new["kappaM"][i, j, k], rtol=1e-13)
    np.testing.assert_allclose(viscosity, new["kappaH"][i, j, k], rtol=1e-13)
    samples.append(dict(case=label, old_energy=float(energy[k]), mixing_length=float(length[k]), kappaH=float(viscosity)))
base = before["base"]
tau = int(base["tau"])
energy = float(base["tke"][i, j, k, tau])
derivative = float(base["tangent_tke"][i, j, k, tau])
coefficient = settings["c_k"] * 100.0
analytic = coefficient * 0.5 / np.sqrt(energy) * derivative
native = float(after["base"]["tangent_kappaH"][i, j, k])
assert after["base"]["tangent_mxl"][i, j, k] == 0
np.testing.assert_allclose(native, analytic, rtol=1e-13)
actual_secant = (samples[1]["kappaH"] - samples[2]["kappaH"]) / 2e-6
affine = []
for epsilon in (1e-6, 3e-7, 1e-7, 3e-8, 1e-8):
    plus = coefficient * np.sqrt(max(energy + epsilon * derivative, 0))
    minus = coefficient * np.sqrt(max(energy - epsilon * derivative, 0))
    fd = (plus - minus) / (2 * epsilon)
    affine.append(dict(epsilon=epsilon, finite_difference=float(fd), relative_error=float(abs(fd / analytic - 1))))
assert affine[0]["relative_error"] > 0.1 and affine[2]["relative_error"] < 2e-3
incoming = next(row for row in growth["incoming_groups"] if row["group"] == "all")["fields"]["temp"]["norm"]
total = growth["measurements"][-1]["fields"]["temp"]["error_norm"]
report = dict(
    status="passed",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    settings=dict(path=str(annual_path), sha256=hashlib.sha256(annual_path.read_bytes()).hexdigest()),
    snapshots=references, interior_column=[72, 12], level=k, samples=samples,
    analytic_derivative=analytic, native_derivative=native, actual_paired_secant=actual_secant,
    affine_finite_differences=affine, local_zero_crossing_radius=energy / abs(derivative),
    incoming_temperature_error_norm=incoming, total_temperature_error_norm=total,
    ocean_steps=0, seconds=time.perf_counter() - started,
    scope="Independent native mixing-length and target diffusivity reconstruction at the saved "
    "846-to-847 transition. The convective cell has fixed 100 m length and Prandtl one, so its "
    "diffusivity is 10 sqrt(E). Native AD matches the analytic derivative, while the existing "
    "1e-6 pair spans substantial curvature. This does not attribute the complete timestep error "
    "or certify a usable finite-difference scale for the full forcing trajectory.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: report[key] for key in ("status", "analytic_derivative", "actual_paired_secant", "local_zero_crossing_radius")}))
