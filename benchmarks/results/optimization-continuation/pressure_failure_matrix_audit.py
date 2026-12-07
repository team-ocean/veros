"""Reconstruct the saved failing pressure problem without ocean integrations."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

root = Path(__file__).resolve().parent
parent = root / "consistent-tke-solver-failure-recovery/result.json"
recovery = json.loads(parent.read_text())
assert recovery["status"] == "reproduced" and recovery["failure_code"] == 2
directory = root / "pressure-failure-matrix-audit"
assert not directory.exists()
directory.mkdir()
started = time.perf_counter()


def reference(record):
    path = Path(record["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
    return path


before_record = next(row for row in recovery["snapshots"] if row["case"].endswith("-before"))
failed_record = next(row for row in recovery["snapshots"] if row["case"].endswith("-failed"))
with np.load(reference(before_record)) as data:
    before = {name: data[name] for name in data.files}
with np.load(reference(failed_record)) as data:
    failed = {name: data[name] for name in data.files}
with np.load(reference(recovery["pressure_coefficients"])) as data:
    coefficients = {name: data[name] for name in data.files}
tau, older = int(before["tau"]), int(before["taum1"])
# Updated tendencies already contain the hydrostatic pressure gradient.
uloc = np.sum((failed["du"][..., tau] + failed["du_mix"]) * failed["maskU"] * failed["dzt"], axis=2)
uloc *= failed["hur"]
vloc = np.sum((failed["dv"][..., tau] + failed["dv_mix"]) * failed["maskV"] * failed["dzt"], axis=2)
vloc *= failed["hvr"]
for value in (uloc, vloc):
    value[-2:] = value[2:4]
    value[:2] = value[-4:-2]
forcing = np.zeros_like(failed["hur"])
forcing[2:-2, 2:-2] = (
    (vloc[3:-1, 2:-2] - vloc[2:-2, 2:-2]) / (failed["cosu"][2:-2] * failed["dxu"][2:-2, None])
    - (failed["cost"][3:-1] * uloc[2:-2, 3:-1] - failed["cost"][2:-2] * uloc[2:-2, 2:-2])
    / (failed["cosu"][2:-2] * failed["dyu"][2:-2])
)
boundary = 2 * failed["dpsi"][..., tau] - failed["dpsi"][..., older]
rhs = np.where(coefficients["boundary_mask"], forcing, boundary) * coefficients["rhs_scale"]
nx, ny = rhs.shape
rows, columns, values = [], [], []
for index, (di, dj) in enumerate(coefficients["offsets"]):
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    valid = (i + di >= 0) & (i + di < nx) & (j + dj >= 0) & (j + dj < ny)
    rows.extend((i * ny + j)[valid])
    columns.extend(((i + di) * ny + j + dj)[valid])
    values.extend(coefficients[f"diagonal_{index}"][valid])
matrix = coo_matrix((values, (rows, columns)), shape=(rhs.size, rhs.size)).tocsr()
matrix.eliminate_zeros()
identity = (matrix.getnnz(axis=1) == 1) & (matrix.diagonal() == 1)
native = failed["dpsi"][..., int(failed["tau"])].reshape(-1).copy()
# The saved timestep has enforced cyclic ghosts after solving. Recover identity rows.
native[identity] = rhs.reshape(-1)[identity]
direct = spsolve(matrix, rhs.reshape(-1))
native_residual = float(np.linalg.norm(matrix @ native - rhs.reshape(-1)))
direct_residual = float(np.linalg.norm(matrix @ direct - rhs.reshape(-1)))
rhs_norm = float(np.linalg.norm(rhs))
physical_tolerance = max(1e-8, 100 * np.finfo(rhs.dtype).eps * rhs_norm)
old_inner_tolerance = max(1e-8, 100 * np.finfo(rhs.dtype).eps) * rhs_norm
assert direct_residual < physical_tolerance / 100
assert physical_tolerance < native_residual < old_inner_tolerance
problem = directory / "problem.npz"
np.savez_compressed(
    problem, **coefficients, forcing=forcing, boundary=boundary, rhs=rhs,
    restored_native_solution=native.reshape(rhs.shape), direct_solution=direct.reshape(rhs.shape),
    identity_rows=identity.reshape(rhs.shape),
)
report = dict(
    status="passed",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    before=before_record, failed=failed_record, coefficients=recovery["pressure_coefficients"],
    problem=dict(path=str(problem), sha256=hashlib.sha256(problem.read_bytes()).hexdigest()),
    native_residual=native_residual, direct_residual=direct_residual, rhs_norm=rhs_norm,
    physical_tolerance=physical_tolerance, original_inner_tolerance=old_inner_tolerance,
    restored_identity_row_count=int(identity.sum()),
    solution_difference_norm=float(np.linalg.norm(native - direct)), ocean_steps=0,
    scope="Independent NumPy reconstruction from saved post-tendency fields and preconditioned "
    "coefficients. Restore identity rows changed by subsequent cyclic ghost enforcement. The "
    "stored interior solution fails the physical gate but meets the old inner gate; sparse LU "
    "resolves the same problem well below the unchanged physical gate.",
    seconds=time.perf_counter() - started,
)
(directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: report[key] for key in ("status", "native_residual", "direct_residual", "seconds")}))
