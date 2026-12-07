"""Measure pressure-solve defects in retained derivative-failure states."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

root = Path(__file__).resolve().parent
output = root / "consistent-tke-saved-pressure-accuracy.json"
assert not output.exists()
started = time.perf_counter()
parent = root / "pressure-failure-matrix-audit/result.json"
audit = json.loads(parent.read_text())
problem = Path(audit["problem"]["path"])
assert hashlib.sha256(problem.read_bytes()).hexdigest() == audit["problem"]["sha256"]
with np.load(problem) as data:
    coefficients = {name: data[name] for name in data.files if name.startswith("diagonal_") or name in ("offsets", "boundary_mask", "rhs_scale")}
shape = coefficients["rhs_scale"].shape
nx, ny = shape
rows, columns, values = [], [], []
for index, (di, dj) in enumerate(coefficients["offsets"]):
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    valid = (i + di >= 0) & (i + di < nx) & (j + dj >= 0) & (j + dj < ny)
    rows.extend((i * ny + j)[valid])
    columns.extend(((i + di) * ny + j + dj)[valid])
    values.extend(coefficients[f"diagonal_{index}"][valid])
matrix = coo_matrix((values, (rows, columns)), shape=(nx * ny, nx * ny)).tocsr()
matrix.eliminate_zeros()
identity = (matrix.getnnz(axis=1) == 1) & (matrix.diagonal() == 1)
inverse = splu(matrix.tocsc())
reports = []
measurements = []
errors = {}
geometry = None
names = ("du", "dv", "du_mix", "dv_mix", "maskU", "maskV", "dzt", "hur", "hvr", "cosu", "cost", "dxu", "dyu", "dpsi", "tau", "taum1", "taup1")
for folder in ("consistent-tke-pressure-fixed-long-gpu", "consistent-tke-pressure-fixed-column-growth",
               "consistent-tke-pressure-fixed-finer-gpu", "consistent-tke-pressure-fixed-finer-small-gpu"):
    report_path = root / folder / "result.json"
    report = json.loads(report_path.read_text())
    reports.append(dict(path=str(report_path), sha256=hashlib.sha256(report_path.read_bytes()).hexdigest()))
    for record in report["snapshots"] if "snapshots" in report else report["state_snapshots"] + report["prior_pass_snapshots"]:
        path = Path(record["path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
        with np.load(path) as data:
            state = {name: data[name] for name in names}
        static = {name: state[name] for name in ("maskU", "maskV", "dzt", "hur", "hvr", "cosu", "cost", "dxu", "dyu")}
        if geometry is None:
            geometry = static
        else:
            for name, value in geometry.items():
                np.testing.assert_array_equal(static[name], value)
        tau, old, older = int(state["tau"]), int(state["taum1"]), int(state["taup1"])
        uloc = np.sum((state["du"][..., old] + state["du_mix"]) * state["maskU"] * state["dzt"], axis=2) * state["hur"]
        vloc = np.sum((state["dv"][..., old] + state["dv_mix"]) * state["maskV"] * state["dzt"], axis=2) * state["hvr"]
        for value in (uloc, vloc):
            value[-2:] = value[2:4]
            value[:2] = value[-4:-2]
        forcing = np.zeros(shape)
        forcing[2:-2, 2:-2] = (
            (vloc[3:-1, 2:-2] - vloc[2:-2, 2:-2]) / (state["cosu"][2:-2] * state["dxu"][2:-2, None])
            - (state["cost"][3:-1] * uloc[2:-2, 3:-1] - state["cost"][2:-2] * uloc[2:-2, 2:-2])
            / (state["cosu"][2:-2] * state["dyu"][2:-2])
        )
        boundary = 2 * state["dpsi"][..., old] - state["dpsi"][..., older]
        rhs = (np.where(coefficients["boundary_mask"], forcing, boundary) * coefficients["rhs_scale"]).reshape(-1)
        native = state["dpsi"][..., tau].reshape(-1).copy()
        native[identity] = rhs[identity]
        direct = inverse.solve(rhs)
        residual = float(np.linalg.norm(matrix @ native - rhs))
        direct_residual = float(np.linalg.norm(matrix @ direct - rhs))
        error = native - direct
        key = (folder, record.get("day", record.get("step", 960)), record.get("epsilon"), record["case"])
        errors[key] = error
        measurements.append(dict(
            source=folder, state=record, residual=residual, rhs_norm=float(np.linalg.norm(rhs)),
            direct_residual=direct_residual, solution_error_norm=float(np.linalg.norm(error)),
            solution_error_max=float(np.max(abs(error))),
        ))
secants = []
for folder in ("consistent-tke-pressure-fixed-finer-gpu", "consistent-tke-pressure-fixed-finer-small-gpu"):
    for epsilon in sorted({key[2] for key in errors if key[0] == folder}):
        delta = (errors[(folder, 960, epsilon, "plus")] - errors[(folder, 960, epsilon, "minus")]) / (2 * epsilon)
        secants.append(dict(source=folder, epsilon=epsilon, pressure_error_secant_norm=float(np.linalg.norm(delta))))
report = dict(
    status="measured",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    reports=reports, measurements=measurements, instantaneous_error_secants=secants,
    ocean_steps=0, seconds=time.perf_counter() - started,
    scope="Independent reconstruction of post-step pressure problems with verified identical static "
    "geometry and saved coefficient matrix. Restore identity rows overwritten by cyclic ghosts. "
    "Sparse LU estimates each instantaneous solve defect and its paired secant; this does not "
    "attribute accumulated trajectory error or establish its effect on heat/overturning.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(status=report["status"], states=len(measurements),
                      max_residual=max(row["residual"] for row in measurements), secants=secants,
                      seconds=report["seconds"])))
