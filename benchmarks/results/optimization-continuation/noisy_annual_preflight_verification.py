"""Independently reconstruct annual transpose and failed finite-scale gates."""

import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
output = root / "noisy-annual-preflight-verification.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"]
    return Path(item["path"])


parent_path = root / "noisy-annual-fixed-preflight-gpu/result.json"
parent = json.loads(parent_path.read_text())
guard_path = root / "noisy-annual-fixed-preflight-gpu-guard.json"
guard = json.loads(guard_path.read_text())
assert parent["status"] == "failed" and "status" not in guard and "stop_reason" not in guard
checked(parent["producer"])
spec = json.loads(checked(parent["specification"]).read_text())
assert spec["numerical_criteria"]["FD_group_rtol"] == 2e-3
assert spec["numerical_criteria"]["FD_group_atol"] == 1e-8
with zipfile.ZipFile(parent["provenance"]["source_snapshot"]) as archive:
    for name, digest in parent["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        assert ref(name)["sha256"] == digest, name
for name, item in parent["provenance"]["native_extensions"].items():
    assert ref(name)["sha256"] == item
with np.load(checked(parent["linearization"])) as archive:
    values, columns, seed, adjoint, chol = [archive[key] for key in
                                           ("values", "columns", "seed", "adjoint", "cholesky")]
assert columns.shape == (3, 3, 64)
dense = np.sum(columns * seed[None, ...], axis=(1, 2))
assert np.allclose(dense, adjoint, rtol=1e-5, atol=1e-9)
rows = []
for sample in parent["derivative_samples"]:
    with np.load(checked(sample["arrays"])) as archive:
        plus, minus = archive["plus"], archive["minus"]
    epsilon = sample["epsilon"]
    raw = ((plus - minus) / (2 * epsilon))[:, :60].reshape(-1)
    target = columns[sample["control"], :, :60].reshape(-1)
    # Solve using NumPy's general dense solver, independently of producer's triangular path.
    difference, expected = np.linalg.solve(chol, np.stack((raw, target), axis=1)).T
    errors = np.linalg.norm((difference - expected).reshape(12, 15), axis=1)
    norms = np.linalg.norm(expected.reshape(12, 15), axis=1)
    passes = errors <= 1e-8 + 2e-3 * norms
    assert int(passes.sum()) == sample["groups_passed"]
    assert np.allclose(errors, sample["group_errors"], rtol=1e-10, atol=1e-10)
    odd_error = np.linalg.norm((plus - minus)[:, :60] / 2 - epsilon * columns[0, :, :60])
    even = np.linalg.norm((plus + minus)[:, :60] / 2 - values[:, :60])
    rows.append(dict(control=sample["control"], epsilon=epsilon, passed_groups=int(passes.sum()),
                     maximum_relative_group_error=float(np.max(errors / norms)),
                     raw_profile_odd_remainder_norm=float(odd_error),
                     raw_profile_even_remainder_norm=float(even)))
assert [row["epsilon"] for row in rows] == spec["numerical_criteria"]["FD_scales"]
assert [row["passed_groups"] for row in rows] == [1, 0, 2, 5]
assert len(parent["checks"]) == 6 and not parent["checks"][-1]["passed"]
assert all(item["passed"] for item in parent["checks"][:-1])
assert all(item["ram_storage_platform"] == "gpu" and item["checkpoint_observation_discrepancy"] == 0
           for item in parent["checkpoint_statistics"])
result = dict(
    status="passed", producer=ref(__file__), parents=[ref(parent_path), ref(guard_path)],
    complete_Jacobian_columns=3, native_window_lengths=[120, 120, 120],
    native_annual_transpose_passes=True, complete_profile_FD_admission_passes=False,
    data_fit_performed=False, profile_FD_samples=rows, new_ocean_steps=0,
    resource_budget=guard["resource_budget"], seconds=time.perf_counter() - started,
    scope="Independent saved-array reconstruction. The prescribed-mixing annual tangent/adjoint agrees at the selected seed and all checkpoint observations replay exactly. The first isopycnal-control Jacobian column fails every configured all-profile finite-scale gate, so noisy fitting was stopped. Removing prognostic turbulent energy is insufficient to obtain this numerical admission. This does not identify a unique cause or show that an infinitesimal derivative is incorrect.",
)
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
