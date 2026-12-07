"""Run the original closure case with an independently validated fine spectrum."""

from pathlib import Path
import hashlib
import json
import time
import traceback

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import numpy as np
from scipy import sparse
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.research import run
from benchmarks.ad_demos.__main__ import write_result
from fine_sparse_coordinates import build

root = Path(__file__).parent
directory = root / "closure-equilibrium-aligned-density"
assert not directory.exists()
directory.mkdir()
config = dict(setup="adjusted_basin", physics="fixed", mode="study", device="cpu", steps=None,
              spinup_steps=0, neutral_policy="nonstable", ram_checkpoints=64, disk_checkpoints=0,
              artifact_directory=str(directory))
started = time.perf_counter()
path = directory / "result.json"


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(record):
    path = Path(record["path"])
    assert reference(path)["sha256"] == record["sha256"]
    return path


matrix_parent = root / "aligned-fine-density-sparse-jacobian/products.json"
matrix_record = json.loads(matrix_parent.read_text())
assert matrix_record["status"] == "passed" and matrix_record["root_gate_passed"]
layout_parent = root / "fine-mode-layout/products.json"
layout = json.loads(layout_parent.read_text())
with np.load(read(layout["layout_snapshot"])) as data:
    arrays = {name: data[name] for name in data.files}
core, embed, _, _, _ = build(layout, arrays)
local = sparse.load_npz(read(matrix_record["local_matrix"]))
insertion = sparse.load_npz(read(matrix_record["pressure_insertion"]))
with np.load(read(matrix_record["pressure_rows"])) as data:
    pressure = data["rows"]
native_parent = root / "aligned-fine-density-native-verification/products.json"
native_record = json.loads(native_parent.read_text())
assert native_record["status"] == "passed"
with np.load(read(native_record["snapshot"])) as data:
    native_values, native_vectors = data["values"], data["full_vectors"]
report = dict(status="running", demo="closure_equilibrium", config=config,
              provenance=collect(config, source_directory=directory/"sources"),
              producer=reference(Path(__file__)), matrix_parent=reference(matrix_parent),
              native_verification=reference(native_parent), provider_audits=[],
              execution_change="Corrected same-domain fine equilibrium reference with production centered density arithmetic. The original state solve starts from each requested initial condition. Fine spectrum coverage and fresh native products are required before returning eigenpairs; every original numerical and scientific check remains active.")


def save():
    report["seconds"] = time.perf_counter()-started
    write_result(path, report)


checks = Checks(on_update=save)
report.update(checks=checks.items, metrics=checks.metrics)
save()


def fine_spectrum(operator, *, k):
    assert operator.shape == (76032, 76032) and k == 4
    audit = dict(status="checking_native_operator", operator_shape=operator.shape, holdouts=[])
    report["provider_audits"].append(audit)
    save()
    rng = np.random.default_rng(1415)
    for trial in range(2):
        vector = rng.normal(size=core.size)
        measured = np.asarray(operator @ embed(vector))[core]
        expected = local @ vector + insertion @ (pressure @ vector)
        error = float(np.linalg.norm(measured-expected)/np.linalg.norm(measured))
        audit["holdouts"].append(dict(trial=trial, relative_error=error))
        save()
        if not error < 1e-10:
            raise RuntimeError(f"Fine reference operator differs from verified spectrum: {error}")
    spectrum_path = root / "aligned-fine-density-dense-spectrum/products.json"
    guard_path = root / "aligned-fine-density-spectrum-current-guard.json"
    audit["status"] = "waiting_for_full_spectrum"
    save()
    deadline = time.monotonic()+3000
    while True:
        spectrum = json.loads(spectrum_path.read_text())
        if spectrum["status"] == "measured" and spectrum.get("phase") == "complete":
            break
        if guard_path.exists():
            guarded = json.loads(guard_path.read_text())
            if guarded.get("status") in ("resource_stop", "error"):
                raise RuntimeError(f"Full-spectrum worker did not complete: {guarded}")
        if time.monotonic() > deadline:
            raise RuntimeError("Fine reference spectrum dependency exceeded its declared wait")
        time.sleep(1)
    assert spectrum["parent"]["sha256"] == reference(matrix_parent)["sha256"]
    with np.load(read(spectrum["snapshot"])) as data:
        all_values = data["values"]
    assert all_values.size == core.size and np.isfinite(all_values).all()
    selected = all_values[np.argsort(abs(all_values))[::-1][:k]]
    values, vectors, matches = [], [], []
    used = set()
    for value in selected:
        choices = np.argsort(abs(native_values-value))
        index = next(int(i) for i in choices if int(i) not in used)
        used.add(index)
        distance = float(abs(native_values[index]-value))
        if distance > 1e-8:
            raise RuntimeError(f"Dominant full-spectrum value needs a new native eigenvector: {value}")
        vector = native_vectors[index]
        image = np.asarray(operator @ vector)
        measured_value = np.vdot(vector, image)/np.vdot(vector, vector)
        residual = float(np.linalg.norm(image-measured_value*vector)/np.linalg.norm(vector))
        if residual >= min(1e-5, abs(1-abs(measured_value))):
            raise RuntimeError(f"Fine reference dominant eigenpair is unresolved: {residual}")
        values.append(measured_value)
        vectors.append(vector)
        matches.append(dict(dense_real=float(value.real), dense_imag=float(value.imag),
                            native_real=float(measured_value.real), native_imag=float(measured_value.imag),
                            value_difference=distance, native_residual=residual))
    audit.update(status="verified", full_spectrum=reference(spectrum_path), full_eigenvalue_count=all_values.size,
                 represented_spectral_radius=float(np.max(abs(all_values))), matched_eigenpairs=matches)
    save()
    return np.asarray(values), np.column_stack(vectors)


original_init = ResearchOcean.__init__


def configure_reference(self, config, case):
    original_init(self, config, case)
    if case.name == "closure_equilibrium":
        original_build = self.sim.build_tracer_reference

        def declared_reference(carry, **kwargs):
            return original_build(carry, stability_solver=fine_spectrum, **kwargs)

        self.sim.build_tracer_reference = declared_reference


ResearchOcean.__init__ = configure_reference
try:
    run("closure_equilibrium", config, checks)
    report.update(status="passed" if all(item["passed"] for item in checks.items) else "failed", completed_case=True)
except Exception as error:
    report.update(status="error", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
save()
print(json.dumps(dict(status=report["status"], seconds=report["seconds"], checks=len(checks.items),
                      failed=[item["name"] for item in checks.items if not item["passed"]], error=report.get("error"))))
