"""Independently audit the failed thirty-day grid admission and native replay."""

import ast
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
output = root / "fixed-grid-thirty-day-verification.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"]
    return Path(item["path"])


path = root / "fixed-grid-thirty-day-study-gpu/result.json"
report = json.loads(path.read_text())
guard_path = root / "fixed-grid-thirty-day-study-gpu-guard.json"
guard = json.loads(guard_path.read_text())
assert report["status"] == "failed" and "status" not in guard and "stop_reason" not in guard
assert not report["completed_study"] and "optimizer" not in report
checked(report["producer"])
spec = json.loads(checked(report["specification"]).read_text())
reference = json.loads(checked(spec["reference"]).read_text())
proof = json.loads(checked(spec["reference_verification"]).read_text())
assert reference["status"] == proof["status"] == "passed" and proof["reference_horizon_days"] == 30
with zipfile.ZipFile(report["provenance"]["source_snapshot"]) as archive:
    for name, digest in report["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        assert ref(name)["sha256"] == digest
oracle_path = root / "fixed_grid_native_verification.py"
oracle = json.loads((root / "fixed-grid-native-verification.json").read_text())
assert ref(oracle_path) == oracle["producer"]
functions = [node for node in ast.parse(oracle_path.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in ("regions", "profiles")]
namespace = dict(np=np, spec=spec, parent=dict(settings=report["settings"]))
exec(compile(ast.Module(body=functions, type_ignores=[]), str(oracle_path), "exec"), namespace)
target = np.asarray(next(row for row in reference["samples"] if row["day"] == 30)["profiles"])
scale = np.array([0.05, 0.02])[:, None, None]
audits = report["derivative_audits"]
assert len(audits) == 1 and audits[0]["label"] == "admission"
audit = audits[0]
assert np.isclose(audit["JVP"], audit["VJP"], rtol=1e-5, atol=1e-9)
assert audit["checkpoint_statistics"]["ram_storage_platform"] == "gpu"
assert audit["checkpoint_statistics"]["reverse_compiler_options"] == {"xla_backend_optimization_level": 0}
with np.load(checked(audit["tangent_state"])) as a, np.load(checked(audit["checkpoint_state"])) as b:
    assert set(a.files) == set(b.files)
    assert all(np.array_equal(a[name], b[name]) for name in a.files)
    replay_count = len(a.files)
    floating = {name: a[name].shape for name in a.files if np.issubdtype(a[name].dtype, np.floating)}
with np.load(checked(audit["carry_gradient"])) as archive:
    assert set(archive.files) == set(floating)
    assert all(archive[name].shape == shape and np.isfinite(archive[name]).all() for name, shape in floating.items())
observations = []
for row in report["evaluations"]:
    if "state" not in row:
        continue
    with np.load(checked(row["state"])) as archive:
        data = {name: archive[name] for name in archive.files}
    profiles = namespace["profiles"](data, namespace["regions"](data))
    np.testing.assert_allclose(profiles, row["profiles"], rtol=1e-12, atol=1e-10)
    value = float(np.mean(((profiles - target) / scale)**2))
    assert np.isclose(value, row["value"], rtol=1e-9, atol=1e-10)
    assert float(data["time"]) == 30 * 86400
    observations.append(dict(coordinate=row["coordinate"], independently_reconstructed_score=value))
samples = []
for row in audit["FD"]:
    with np.load(checked(row["arrays"])) as archive:
        plus, minus = archive["plus"], archive["minus"]
    difference = ((np.mean(((plus - target) / scale)**2) - np.mean(((minus - target) / scale)**2))
                  / (2 * row["epsilon"]))
    assert np.isclose(difference, row["difference"], rtol=1e-10, atol=1e-10)
    tangent = np.asarray(audit["profile_tangent"])
    error = np.linalg.norm(((plus - minus) / (2 * row["epsilon"]) - tangent) / scale, axis=2)
    norm = np.linalg.norm(tangent / scale, axis=2)
    groups = error <= 1e-8 + 2e-3 * norm
    assert np.array_equal(groups, row["groups_pass"])
    assert not groups.any() and not np.isclose(difference, audit["JVP"], rtol=2e-3, atol=1e-8)
    samples.append(dict(epsilon=row["epsilon"], scalar_FD=float(difference), passing_groups=int(groups.sum()),
                        group_relative_errors=(error / norm).tolist()))
assert len(samples) == 3 and report["checks"][-1]["passed"] is False
result = dict(status="passed", producer=ref(__file__), parents=[ref(path), ref(guard_path), ref(oracle_path)],
              native_transpose_passes=True, all_native_endpoint_fields_bitwise=replay_count,
              all_floating_carry_gradients_finite=len(floating), ordinary_reconstructed_scores=observations,
              full_profile_and_objective_FD_admission_passes=False, samples=samples,
              optimization_performed=False, new_ocean_steps=0, resource_budget=guard["resource_budget"],
              seconds=time.perf_counter() - started,
              scope="Independent saved-array native replay, full floating-gradient finiteness, physical-coordinate quadrature and finite-difference reconstruction. The thirty-day checkpoint pullback agrees with JVP but every configured ordinary profile/objective scale fails. No grid fit or scientific target result follows. A discontinuity or short locally linear range remains distinct from an incorrect infinitesimal derivative.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status="passed", native_replay_fields=replay_count, gradient_fields=len(floating), samples=samples)))
