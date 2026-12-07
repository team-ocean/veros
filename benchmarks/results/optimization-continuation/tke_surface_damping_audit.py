"""Reconstruct the saved TKE amplification without executing the ocean model."""

from pathlib import Path
import hashlib
import json
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
output = root / "tke-surface-damping-audit.json"
assert not output.exists()
started = time.perf_counter()


def reference(path):
    path = Path(path)
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


parent = root / "early-field-frontier/products.json"
prior = json.loads(parent.read_text())
attribution_path = root / "tke-error-attribution.json"
attribution = json.loads(attribution_path.read_text())
assert prior["status"] == attribution["status"] == "measured"
assert prior["trigger_day"] == 4
inputs = []


def snapshot(day, label):
    item = next(row for row in prior["snapshots"] if Path(row["path"]).name == f"state-{day}-{label}.npz")
    assert reference(item["path"])["sha256"] == item["sha256"]
    inputs.append(item)
    with np.load(item["path"]) as archive:
        return {name: archive[name] for name in archive.files}


base = snapshot(3, "base")
next_base = snapshot(4, "base")
plus = snapshot(3, "plus")
minus = snapshot(3, "minus")
source = Path(prior["provenance"]["source_snapshot"])
with zipfile.ZipFile(source) as archive:
    for name in ("veros/core/tke.py", "veros/core/utilities.py", "veros/setups/global_4deg/global_4deg.py"):
        assert hashlib.sha256(archive.read(name)).hexdigest() == prior["provenance"]["source_sha256"][name]
    setup = archive.read("veros/setups/global_4deg/global_4deg.py").decode()
    for assignment in (
        "settings.dt_mom = 1800.0",
        "settings.c_eps = 0.7",
        "settings.alpha_tke = 30.0",
        "settings.mxl_min = 1e-8",
        "settings.kappaM_min = 2e-4",
    ):
        assert assignment in setup

tau = int(base["tau"])
energy = base["tke"][..., tau]
seed = np.zeros_like(energy)
seed[..., -1] = (plus["tke"][..., -1, tau] - minus["tke"][..., -1, tau]) / 2e-5 - base["tangent_tke"][..., -1, tau]
sqrt = np.sqrt(np.maximum(energy, 0))
dsqrt = np.divide(seed, 2 * sqrt, out=np.zeros_like(seed), where=sqrt > 0)
factor = np.sqrt(2) / np.sqrt(np.maximum(base["Nsqr"][..., tau], 1e-12)) * base["maskW"]
raw_length, dlength = factor * sqrt, factor * dsqrt


def minimum(a, da, b, db):
    return np.minimum(a, b), np.where(a < b, da, np.where(a > b, db, 0.5 * (da + db)))


def limited_length(floor_first):
    value, derivative = raw_length.copy(), dlength.copy()
    if floor_first:
        derivative = np.where(value > 1e-8, derivative, np.where(value < 1e-8, 0, 0.5 * derivative))
        value = np.maximum(value, 1e-8)
    for k in range(value.shape[-1] - 2, -1, -1):
        value[..., k], derivative[..., k] = minimum(
            value[..., k], derivative[..., k], value[..., k + 1] + base["dzt"][k + 1], derivative[..., k + 1]
        )
    value[..., -1], derivative[..., -1] = minimum(value[..., -1], derivative[..., -1], 1e-8 + base["dzt"][-1], 0)
    for k in range(1, value.shape[-1]):
        value[..., k], derivative[..., k] = minimum(
            value[..., k], derivative[..., k], value[..., k - 1] + base["dzt"][k], derivative[..., k - 1]
        )
    derivative = np.where(value > 1e-8, derivative, np.where(value < 1e-8, 0, 0.5 * derivative))
    return np.maximum(value, 1e-8), derivative


length, dl = limited_length(False)
early_floor_length, early_floor_dl = limited_length(True)
wet = base["maskW"] > 0
np.testing.assert_allclose(length[wet], next_base["mxl"][wet], rtol=1e-14, atol=1e-15)
np.testing.assert_array_equal(dl[wet], early_floor_dl[wet])
native = next(row for row in attribution["groups"] if row["group"] == "surface_tke")
location = tuple(native["max_output_index"])
i, j, k = location[0] + 2, location[1] + 2, location[2]
np.testing.assert_array_equal(next_base["kappaM"][i, j], np.full(energy.shape[-1], 2e-4))
np.testing.assert_array_equal(dl[i, j], np.zeros(energy.shape[-1]))
assert k == energy.shape[-1] - 2 and energy[i, j, -1] > 0

dt, c_eps, alpha = 1800.0, 0.7, 30.0
width = base["dzw"].copy()
width[-1] *= 0.5
viscosity = next_base["kappaM"][i, j]
rate = c_eps * sqrt[i, j] / length[i, j]
drate = c_eps / length[i, j, -1] * dsqrt[i, j, -1]
raw_surface = next_base["tke_diss"][i, j, -1] / rate[-1]
assert raw_surface < 0
delta = dt / base["dzt"][1:] * alpha * 0.5 * (viscosity[:-1] + viscosity[1:])
matrix = np.eye(energy.shape[-1])
bottom = int(base["kbot"][i, j]) - 1
for level in range(bottom, energy.shape[-1]):
    matrix[level, level] += dt * rate[level]
    if level > bottom:
        matrix[level, level] += delta[level - 1] / width[level]
        matrix[level, level - 1] = -delta[level - 1] / width[level]
    if level < energy.shape[-1] - 1:
        matrix[level, level] += delta[level] / width[level]
        matrix[level, level + 1] = -delta[level] / width[level]
rhs = np.zeros(energy.shape[-1])
rhs[-1] = -dt * drate * raw_surface
product = np.linalg.solve(matrix, rhs)
product[-1] = 0  # derivative of the recorded active surface clipping branch
np.testing.assert_allclose(product[k], native["max_output_value"], rtol=1e-12, atol=1e-15)

# A surface constraint imposed inside this linear solve removes this particular
# coefficient-to-interior path. This is an algebraic diagnostic, not a model run.
constrained_matrix = matrix.copy()
constrained_matrix[-1] = 0
constrained_matrix[-1, -1] = 1
constrained_rhs = rhs.copy()
constrained_rhs[-1] = 0
constrained_product = np.linalg.solve(constrained_matrix, constrained_rhs)
np.testing.assert_array_equal(constrained_product, np.zeros_like(constrained_product))

report = dict(
    status="passed",
    producer=reference(__file__),
    parent=reference(parent),
    native_attribution=reference(attribution_path),
    source_archive=reference(source),
    snapshots=inputs,
    scope="Independent NumPy reconstruction of the worst saved day-three/four surface-error amplification. "
    "This isolates a local mechanism; it neither establishes a ten-year remedy nor adopts different physics.",
    new_ocean_evaluations=0,
    early_mixing_length_floor=dict(
        max_primal_change=float(np.max(abs(length - early_floor_length)[wet])),
        max_directional_change=float(np.max(abs(dl - early_floor_dl)[wet])),
        supported_remedy=False,
    ),
    damping_reconstruction=dict(
        interior_index=list(location),
        saved_surface_energy=float(energy[i, j, -1]),
        surface_input_error=float(seed[i, j, -1]),
        sqrt_directional_error=float(dsqrt[i, j, -1]),
        mixing_length=float(length[i, j, -1]),
        raw_implicit_surface_energy=float(raw_surface),
        damping_rate_directional_error=float(drate),
        matrix_condition_number=float(np.linalg.cond(matrix)),
        predicted_interior_error=float(product[k]),
        native_interior_error=native["max_output_value"],
        absolute_reconstruction_error=float(abs(product[k] - native["max_output_value"])),
        constrained_surface_coefficient_contribution=float(constrained_product[k]),
    ),
    next_gate="If pursuing an implicit surface constraint, first verify its energy correction, active-set "
    "consistency and native one-step derivative. No long trajectory is justified by this column audit alone.",
    seconds=time.perf_counter() - started,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(status=report["status"], seconds=report["seconds"], **report["damping_reconstruction"])))
