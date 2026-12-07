"""Full represented spectrum after a measured dense eigensolver cost pilot."""

from pathlib import Path
import hashlib
import json
import os
import time

os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np
from scipy import sparse, linalg
from threadpoolctl import threadpool_info

root = Path(__file__).parent
directory = root / "aligned-fine-density-dense-spectrum"
assert not directory.exists()
directory.mkdir()
parent = root / "aligned-fine-density-sparse-jacobian/products.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "passed" and prior["root_gate_passed"] and prior["root_residual"] < 1e-12


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(record):
    path = Path(record["path"])
    assert reference(path)["sha256"] == record["sha256"]
    return path


local = sparse.load_npz(read(prior["local_matrix"]))
insertion = sparse.load_npz(read(prior["pressure_insertion"]))
with np.load(read(prior["pressure_rows"])) as data:
    pressure = data["rows"]
native_parent = root / "fine-sparse-native-verification/products.json"
native = json.loads(native_parent.read_text())
assert native["status"] == "passed" and len(native["eigenpairs"]) == 8
cost_parent = root / "fine-dense-cost/products.json"
cost = json.loads(cost_parent.read_text())
assert cost["status"] == "measured"
dominance_parent = root / "fine-sparse-dominance/products.json"
assert json.loads(dominance_parent.read_text())["runs"][0]["status"] != "converged"
started, cpu_started = time.perf_counter(), time.process_time()
output = directory / "products.json"
report = dict(status="running", producer=reference(Path(__file__)), parent=reference(parent),
              retained_mode_hint=reference(native_parent), cost_pilot=reference(cost_parent),
              prior_arnoldi_cost_evidence=reference(dominance_parent), pid=os.getpid(), affinity=sorted(os.sched_getaffinity(0)),
              threadpools=threadpool_info(), phase="assembly", dimension=local.shape[0],
              matrix_bytes=local.shape[0]**2*8, new_ocean_operator_calls=0)


def save():
    report.update(seconds=time.perf_counter()-started, cpu_seconds=time.process_time()-cpu_started)
    output.write_text(json.dumps(report, indent=2)+"\n")


save()
matrix = np.empty(local.shape, dtype=float, order="F")
for column in range(0, local.shape[0], 128):
    end = min(column+128, local.shape[0])
    matrix[:, column:end] = local[:, column:end].toarray() + insertion @ pressure[:, column:end]
    report["assembled_columns"] = end
    if end % 1024 == 0:
        save()
report.update(phase="eigenvalues", assembly_seconds=time.perf_counter()-started)
save()
begin = time.perf_counter()
values = linalg.eigvals(matrix, overwrite_a=True, check_finite=False)
elapsed = time.perf_counter()-begin
assert values.size == local.shape[0] and np.isfinite(values).all()
positive, negative = values[values.imag > 0], values[values.imag < 0]
assert positive.size == negative.size
np.testing.assert_allclose(positive, negative.conjugate(), rtol=1e-12, atol=1e-13)
target = directory / "eigenvalues.npz"
np.savez_compressed(target, values=values)
order = np.argsort(abs(values))[::-1]
top = [dict(real=float(values[index].real), imag=float(values[index].imag), modulus=float(abs(values[index])))
       for index in order[:20]]
report.update(status="measured", phase="complete", eigenvalue_seconds=elapsed,
              finite_eigenvalues=int(values.size), spectral_radius=float(np.max(abs(values))),
              eigenvalues_on_or_outside_unit_circle=int(np.sum(abs(values) >= 1)), top=top,
              snapshot=reference(target),
              scope="All eigenvalues of the independently verified 20224-coordinate sparse-plus-pressure representation, computed by the dense real nonsymmetric LAPACK eigensolver. Assembly uses column blocks and an overwritten Fortran array to limit memory. Dominant represented values still require linkage to independently verified original full-state eigenvectors before a native stability certificate or case acceptance.")
save()
print(json.dumps(dict(seconds=report["seconds"], cpu_seconds=report["cpu_seconds"],
                      spectral_radius=report["spectral_radius"], top=top[:8])))
