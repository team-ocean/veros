"""Direct shifted inverse of the verified sparse-plus-pressure Jacobian."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np
from scipy import sparse, linalg
from scipy.sparse.linalg import splu, LinearOperator, eigs, ArpackNoConvergence

root = Path(__file__).parent
directory = root / "aligned-fine-density-sparse-inverse"
assert not directory.exists()
directory.mkdir()
parent = root / "aligned-fine-density-sparse-jacobian/products.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "passed" and prior["root_gate_passed"]


def read(reference):
    path = Path(reference["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["sha256"]
    return path


local = sparse.load_npz(read(prior["local_matrix"]))
insertion = sparse.load_npz(read(prior["pressure_insertion"]))
with np.load(read(prior["pressure_rows"])) as data:
    pressure = data["rows"]
with np.load(read(prior["layout_snapshot"])) as data:
    core, candidate = data["core"], data["full_candidate"]
started = time.perf_counter()
report = dict(status="running", producer=dict(path=str(Path(__file__).resolve()),
              sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              parent=dict(path=str(parent.resolve()), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
              phase="local_factorization", shift=1.0, dimension=local.shape[0],
              new_ocean_operator_calls=0, inverse_applications=0)
output = directory / "products.json"


def save():
    report["seconds"] = time.perf_counter() - started
    output.write_text(json.dumps(report, indent=2) + "\n")


save()
begin = time.perf_counter()
factor = splu((sparse.eye(local.shape[0]) - local).tocsc())
report.update(local_factor_seconds=time.perf_counter()-begin,
              local_factor_nonzeros=factor.L.nnz+factor.U.nnz, phase="pressure_schur")
save()
begin = time.perf_counter()
images = factor.solve(insertion.toarray(order="F"))
schur = np.eye(pressure.shape[0]) - pressure @ images
schur_factor, pivots = linalg.lu_factor(schur)
report.update(pressure_schur_seconds=time.perf_counter()-begin,
              pressure_schur_condition=float(np.linalg.cond(schur)), phase="solve_verification", checks=[])
save()


def matrix(vector):
    return local @ vector + insertion @ (pressure @ vector)


def direct(rhs):
    base = factor.solve(rhs)
    return base + images @ linalg.lu_solve((schur_factor, pivots), pressure @ base)


def transpose(rhs):
    correction = pressure.T @ linalg.lu_solve((schur_factor, pivots), images.T @ rhs, trans=1)
    return factor.solve(rhs + correction, trans="T")


maximum_error = [0.0]


def solve(rhs):
    report["inverse_applications"] += 1
    if not np.any(rhs):
        return np.zeros_like(rhs)
    solution = direct(rhs)
    for refinement in range(3):
        residual = rhs - (solution - matrix(solution))
        error = float(np.max(abs(residual)) / np.max(abs(rhs)))
        if error < 1e-10:
            break
        solution += direct(residual)
    maximum_error[0] = max(maximum_error[0], error)
    assert error < 1e-7, error
    return solution


rng = np.random.default_rng(1115)
for name, rhs in (("random", rng.normal(size=local.shape[0])), ("saved_mode", candidate[core].real)):
    begin = time.perf_counter()
    solution = solve(rhs)
    error = float(np.max(abs(solution-matrix(solution)-rhs))/np.max(abs(rhs)))
    row = dict(name=name, original_equation_residual=error, seconds=time.perf_counter()-begin)
    report["checks"].append(row)
    save()
    assert error < 1e-7
    target = directory / (name+".npz")
    np.savez_compressed(target, rhs=rhs, solution=solution)
    row["snapshot"] = dict(path=str(target.resolve()), sha256=hashlib.sha256(target.read_bytes()).hexdigest())
left, right = rng.normal(size=local.shape[0]), rng.normal(size=local.shape[0])
lhs, rhs = np.vdot(left, direct(right)), np.vdot(transpose(left), right)
report["transpose_dot_relative_error"] = float(abs(lhs-rhs)/max(abs(lhs), abs(rhs), 1e-30))
assert np.isclose(lhs, rhs, rtol=1e-9, atol=1e-9), (lhs, rhs)
target = directory / "woodbury.npz"
np.savez(target, images=images, schur_factor=schur_factor, pivots=pivots)
report["woodbury_snapshot"] = dict(path=str(target.resolve()), sha256=hashlib.sha256(target.read_bytes()).hexdigest())
report["phase"] = "shift_invert_arnoldi"
save()
calls = [0]


class OperatorBudget(Exception):
    pass


def inverse(vector):
    calls[0] += 1
    if calls[0] > 600:
        raise OperatorBudget()
    result = solve(vector)
    if calls[0] % 16 == 0:
        report["inverse_operator_calls"] = calls[0]
        report["maximum_inverse_residual"] = maximum_error[0]
        save()
    return result


operator = LinearOperator(local.shape, matvec=inverse, dtype=float)
begin = time.perf_counter()
try:
    inverse_values, vectors = eigs(operator, k=8, which="LM", ncv=40, tol=1e-11, maxiter=20,
                                  v0=candidate[core].real + 1e-3*rng.normal(size=core.size))
    report["arnoldi_stopping"] = "converged"
except ArpackNoConvergence as error:
    inverse_values, vectors = error.eigenvalues, error.eigenvectors
    report["arnoldi_stopping"] = "iteration_limit"
except OperatorBudget:
    inverse_values, vectors = np.empty(0, complex), np.empty((core.size, 0), complex)
    report["arnoldi_stopping"] = "operator_budget"
values = 1 - 1/inverse_values
rows = []
for index, value in enumerate(values):
    vector = vectors[:, index]/np.linalg.norm(vectors[:, index])
    error = float(np.linalg.norm(matrix(vector)-value*vector))
    rows.append(dict(real=float(value.real), imag=float(value.imag), modulus=float(abs(value)),
                     represented_matrix_residual=error))
target = directory / "eigenvectors.npz"
np.savez_compressed(target, values=values, vectors=vectors, core=core)
report.update(status="measured", phase="complete", inverse_operator_calls=calls[0],
              maximum_inverse_residual=maximum_error[0], eigenpairs=rows,
              arnoldi_seconds=time.perf_counter()-begin,
              snapshot=dict(path=str(target.resolve()), sha256=hashlib.sha256(target.read_bytes()).hexdigest()),
              scope="Direct Woodbury inverse at shift one of the independently verified sparse-plus-pressure representation. Original represented-equation residuals and inverse transpose are checked. Shift-invert targets eight modes nearest one; these are not asserted to be the largest-modulus modes or independently verified native full-state eigenpairs.")
save()
print(json.dumps(dict(seconds=report["seconds"], factor_seconds=report["local_factor_seconds"],
                      stopping=report["arnoldi_stopping"], eigenpairs=rows)))
