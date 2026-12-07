"""Reconstruct the native column source, correction and experimental balance."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

root = Path(__file__).resolve().parent
output = root / "tke-surface-constraint-column-audit.json"
assert not output.exists()
started = time.perf_counter()
parent = root / "tke-surface-damping-audit.json"
proof = json.loads(parent.read_text())
assert proof["status"] == "passed"
snapshots = {}
for row in proof["snapshots"]:
    path = Path(row["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    if path.name in ("state-3-base.npz", "state-4-base.npz"):
        with np.load(path) as data:
            snapshots[path.name] = {name: data[name] for name in data.files}
a, b = snapshots["state-3-base.npz"], snapshots["state-4-base.npz"]
point = proof["damping_reconstruction"]["interior_index"]
i, j = point[0] + 2, point[1] + 2
dt = 1800.0
tau = int(a["tau"])
width = a["dzw"].copy()
width[-1] *= 0.5
rate = 0.7 * b["sqrttke"][i, j] / b["mxl"][i, j]
viscosity = b["kappaM"][i, j]
delta = dt / a["dzt"][1:] * 30 * 0.5 * (viscosity[:-1] + viscosity[1:])
nz = len(width)
bottom = int(a["kbot"][i, j]) - 1
matrix = np.eye(nz)
for k in range(bottom, nz):
    matrix[k, k] += dt * rate[k]
    if k > bottom:
        matrix[k, k] += delta[k - 1] / width[k]
        matrix[k, k - 1] = -delta[k - 1] / width[k]
    if k < nz - 1:
        matrix[k, k] += delta[k] / width[k]
        matrix[k, k + 1] = -delta[k] / width[k]
forcing = sum(
    sign * b[name][i, j]
    for name, sign in (
        ("K_diss_v", 1),
        ("P_diss_v", -1),
        ("P_diss_adv", -1),
        ("P_diss_nonlin", -1),
        ("eke_diss_tke", 1),
        ("eke_diss_iw", 1),
        ("K_diss_bot", 1),
    )
)
rhs = a["tke"][i, j, :, tau] + dt * forcing
rhs[-1] += dt * b["forc_tke_surface"][i, j] / width[-1]
rhs[:bottom] = 0
native_raw = np.linalg.solve(matrix, rhs)
np.testing.assert_allclose(rate * native_raw, b["tke_diss"][i, j], rtol=1e-12, atol=1e-23)
np.testing.assert_allclose(native_raw[-1], proof["damping_reconstruction"]["raw_implicit_surface_energy"], rtol=1e-13)
native_clipped = native_raw.copy()
native_clipped[-1] = 0
np.testing.assert_allclose(b["tke_surf_corr"][i, j], -native_raw[-1] * width[-1] / dt, rtol=1e-13)
constrained = matrix.copy()
constrained[-1] = 0
constrained[-1, -1] = 1
constrained_rhs = rhs.copy()
constrained_rhs[-1] = 0
experimental = np.linalg.solve(constrained, constrained_rhs)
correction_rhs = (matrix @ experimental - rhs)[-1]
correction = correction_rhs * width[-1] / dt
assert correction >= 0 and experimental[-1] == 0
np.testing.assert_allclose((matrix @ experimental - rhs)[bottom:-1], 0, atol=1e-18)
balance = np.sum(width[bottom:] * ((1 + dt * rate[bottom:]) * experimental[bottom:] - rhs[bottom:]))
energy_error = abs(balance - width[-1] * correction_rhs)
assert energy_error < 1e-16
report = dict(
    status="passed",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    new_ocean_evaluations=0,
    scope="Independent source and energy reconstruction of one saved full-cell column. The experimental "
    "constraint changes the correction discretization; it does not enforce interior TKE positivity.",
    native_dissipation_max_error=float(np.max(abs(rate * native_raw - b["tke_diss"][i, j]))),
    native_surface_correction=float(b["tke_surf_corr"][i, j]),
    experimental_surface_correction=float(correction),
    native_below_surface_energy=float(native_raw[-2]),
    experimental_below_surface_energy=float(experimental[-2]),
    experimental_energy_balance_error=float(energy_error),
    column_energy_change_vs_native_clipping=float(
        np.sum(width[bottom:] * (experimental[bottom:] - native_clipped[bottom:]))
    ),
    seconds=time.perf_counter() - started,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: value for key, value in report.items() if key not in ("producer", "parent")}))
