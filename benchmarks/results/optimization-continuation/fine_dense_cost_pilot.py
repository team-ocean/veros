"""Time representative principal patches before a full-spectrum calculation."""

from pathlib import Path
import hashlib
import json
import os
import time

os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np
from scipy import sparse, linalg

root = Path(__file__).parent
directory = root / "fine-dense-cost"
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
with np.load(read(prior["layout_snapshot"])) as data:
    locations = data["locations"]
started = time.perf_counter()
output = directory / "products.json"
report = dict(status="running", producer=dict(path=str(Path(__file__).resolve()),
              sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              parent=dict(path=str(parent.resolve()), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
              blas_threads=2, patches=[], new_ocean_operator_calls=0,
              full_dimension=local.shape[0], full_matrix_bytes=local.shape[0]**2*8)


def save():
    report["seconds"] = time.perf_counter()-started
    output.write_text(json.dumps(report, indent=2)+"\n")


save()
for side in (4, 6, 8):
    selected = np.flatnonzero((locations[:, 0] >= 2) & (locations[:, 0] < side+2)
                             & (locations[:, 1] >= 2) & (locations[:, 1] < side+2))
    matrix = np.asfortranarray(local[selected][:, selected].toarray()
                              + insertion[selected] @ pressure[:, selected])
    begin = time.perf_counter()
    values = linalg.eigvals(matrix, overwrite_a=True, check_finite=False)
    elapsed = time.perf_counter()-begin
    report["patches"].append(dict(side=side, dimension=selected.size, eigenvalue_seconds=elapsed,
                                  cubic_full_seconds=elapsed*(local.shape[0]/selected.size)**3,
                                  finite_eigenvalues=bool(np.isfinite(values).all())))
    save()
    del matrix, values
report.update(status="measured", scope="Wall time of dense eigenvalues on complete-coordinate principal spatial patches of the verified matrix, with two BLAS threads. Cubic extrapolations are cost estimates, not full-grid timing, stability evidence, or a guaranteed runtime bound. Full dense assembly can use column blocks to avoid extra full-matrix copies.")
save()
print(json.dumps(report))
