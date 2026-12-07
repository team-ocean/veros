"""Largest-modulus Arnoldi on the independently verified Jacobian matrix."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigs, ArpackNoConvergence

root = Path(__file__).parent
directory = root / "fine-sparse-dominance"
assert not directory.exists()
directory.mkdir()
parent = root / "fine-sparse-jacobian/products.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "passed"


def read(reference):
    path = Path(reference["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["sha256"]
    return path


local = sparse.load_npz(read(prior["local_matrix"]))
insertion = sparse.load_npz(read(prior["pressure_insertion"]))
with np.load(read(prior["pressure_rows"])) as data:
    pressure = data["rows"]
inverse_parent = root / "fine-sparse-inverse/products.json"
inverse_record = json.loads(inverse_parent.read_text())
with np.load(read(inverse_record["snapshot"])) as data:
    inverse_vectors = data["vectors"]
native_parent = root / "fine-sparse-native-verification/products.json"
assert json.loads(native_parent.read_text())["status"] == "passed"
started = time.perf_counter()
output = directory / "products.json"
report = dict(status="running", producer=dict(path=str(Path(__file__).resolve()),
              sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              parent=dict(path=str(parent.resolve()), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
              inverse_parent=dict(path=str(inverse_parent.resolve()), sha256=hashlib.sha256(inverse_parent.read_bytes()).hexdigest()),
              native_parent=dict(path=str(native_parent.resolve()), sha256=hashlib.sha256(native_parent.read_bytes()).hexdigest()),
              runs=[], new_ocean_operator_calls=0, requested_eigenpairs=4, arnoldi_vectors=240,
              max_iterations=30, tolerance=1e-12, operator_budget_per_start=8000)


def save():
    report["seconds"] = time.perf_counter()-started
    output.write_text(json.dumps(report, indent=2)+"\n")


def matrix(v):
    return local @ v + insertion @ (pressure @ v)


class OperatorBudget(Exception):
    pass


rng = np.random.default_rng(1315)
stored = {}
for name in ("hinted", "independent"):
    random = rng.normal(size=local.shape[0])
    random /= np.linalg.norm(random)
    if name == "hinted":
        hint = inverse_vectors.real.sum(axis=1)
        hint /= np.linalg.norm(hint)
        initial = random + hint
    else:
        initial = random
    row = dict(name=name, status="running", operator_calls=0)
    report["runs"].append(row)
    save()
    begin = time.perf_counter()

    def apply(v):
        row["operator_calls"] += 1
        if row["operator_calls"] > report["operator_budget_per_start"]:
            raise OperatorBudget()
        result = matrix(v)
        if row["operator_calls"] % 256 == 0:
            row["seconds"] = time.perf_counter()-begin
            save()
        return result

    operator = LinearOperator(local.shape, matvec=apply, dtype=float)
    try:
        values, vectors = eigs(operator, k=4, which="LM", v0=initial, ncv=240, maxiter=30, tol=1e-12)
        row["status"] = "converged"
    except ArpackNoConvergence as error:
        values, vectors = error.eigenvalues, error.eigenvectors
        row["status"] = "iteration_limit"
    except OperatorBudget:
        values, vectors = np.empty(0, complex), np.empty((local.shape[0], 0), complex)
        row["status"] = "operator_budget"
    row["seconds"] = time.perf_counter()-begin
    row["eigenpairs"] = []
    for index, value in enumerate(values):
        vector = vectors[:, index]/np.linalg.norm(vectors[:, index])
        error = float(np.linalg.norm(matrix(vector)-value*vector))
        row["eigenpairs"].append(dict(real=float(value.real), imag=float(value.imag), modulus=float(abs(value)),
                                      represented_matrix_residual=error))
    stored[name+"_values"], stored[name+"_vectors"] = values, vectors
    save()
    if row["status"] != "converged":
        break
target = directory / "eigenvectors.npz"
np.savez_compressed(target, **stored)
agreement = bool(len(report["runs"]) == 2 and all(row["status"] == "converged" for row in report["runs"])
                 and np.allclose(np.sort_complex(stored["hinted_values"]), np.sort_complex(stored["independent_values"]),
                                 rtol=1e-8, atol=1e-10))
report.update(status="measured", independent_start_agrees=agreement,
              snapshot=dict(path=str(target.resolve()), sha256=hashlib.sha256(target.read_bytes()).hexdigest()),
              scope="Ordinary largest-modulus Arnoldi, rather than nearest-shift selection, on the verified native representation. A mixed known-mode/random start is followed by an independent random start if it converges. Four requested eigenpairs, larger retained subspace and original full-state lifting gates remain; represented eigenpair convergence alone is not a native stability certificate.")
save()
print(json.dumps(dict(seconds=report["seconds"], runs=report["runs"], agreement=agreement)))
