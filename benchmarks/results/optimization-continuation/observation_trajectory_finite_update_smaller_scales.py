"""Investigate the retained annual finite-update failure without repeating AD."""

from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import time
import traceback
import zipfile

root = Path(__file__).resolve().parent
parent_path = root.parent / "optimization-m1/corrected-gpu-verification/observation_trajectory.json"
parent = json.loads(parent_path.read_text())
previous_path = root / "observation-trajectory-finite-update-scales/result.json"
previous = json.loads(previous_path.read_text())
assert previous["status"] == "measured" and previous["original_update_replay_maximum_error"] == 0
assert previous["parent"]["sha256"] == hashlib.sha256(parent_path.read_bytes()).hexdigest()
directory = root / "observation-trajectory-finite-update-smaller-scales"
assert not directory.exists()
directory.mkdir()
physics = directory / "physics"
source_archive = Path(parent["provenance"]["source_snapshot"])
with zipfile.ZipFile(source_archive) as archive:
    for name, digest in parent["provenance"]["source_sha256"].items():
        assert name.startswith(("veros/", "benchmarks/ad_demos/")) and ".." not in Path(name).parts
        content = archive.read(name)
        assert hashlib.sha256(content).hexdigest() == digest, name
        target = physics / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
for name, digest in parent["provenance"]["native_extensions"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    target = physics / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(name, target)
assets = parent["provenance"]["assets"]
for record in assets.values():
    assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
manifest = {name: {key: record[key] for key in ("url", "md5")} for name, record in assets.items()}
(physics / "veros/setups/global_4deg/assets.json").write_text(json.dumps(manifest))
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
sys.path.insert(0, str(physics))
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax.numpy as jnp
import numpy as np
import veros
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.finite_response import FiniteResponse
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.research import control_indices
from benchmarks.ad_demos.research_ocean import CONTROL_NAMES, ResearchOcean
from benchmarks.ad_demos.responses import Response
from veros.checkpointing import CheckpointedIntegrator

assert Path(veros.__file__).resolve().is_relative_to(physics)
assert Path(sys.modules[Response.__module__].__file__).resolve().is_relative_to(physics)
started = time.perf_counter()
config = dict(parent["config"], artifact_directory=str(directory))
output = directory / "result.json"
original = next(row for row in parent["checks"] if row["name"] == "finite T/S observation prediction")
assert not original["passed"]
report = dict(status="running", config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parent=dict(path=str(parent_path),sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()), original_source_archive=dict(path=str(source_archive),sha256=hashlib.sha256(source_archive.read_bytes()).hexdigest()), provenance=dict(versions={name: importlib.metadata.version(name) for name in parent["provenance"]["versions"]}, frozen_package_root=str(physics), runtime={name: getattr(veros.runtime_settings, name) for name in parent["provenance"]["runtime"]}), frozen_sources_verified=parent["provenance"]["source_sha256"], previous_scale_audit=dict(path=str(previous_path),sha256=hashlib.sha256(previous_path.read_bytes()).hexdigest()), prior_samples=previous["samples"], original_failed_check=original, samples=[], checks=[], completed_case=False, new_adjoint_evaluations=0, scope="Extend the source-frozen annual T/S profile diagnosis below 1e-5. Reuse the saved baseline only after bitwise replay of the original 1e-3 update. Run paired scales from 3e-6 to 1e-8, stopping after two all-profile derivative matches at the unchanged 2e-3 norm tolerance. Preserve all five previous scales and the original failed finite update. No new AD or case promotion.")


def save():
    report["seconds"] = time.perf_counter()-started
    write_result(output, report)


def reject(*args, **kwargs):
    raise AssertionError("Scale investigation must not perform a new tangent or adjoint integration")


CheckpointedIntegrator.value_and_grad = reject
FiniteResponse.jvp = FiniteResponse.vjp = FiniteResponse.jacobian = reject
save()
try:
    assert report["provenance"]["versions"] == parent["provenance"]["versions"]
    assert report["provenance"]["runtime"] == parent["provenance"]["runtime"]
    ocean = ResearchOcean(config, CASES["observation_trajectory"])
    assert dict(ocean.sim.state.settings.items()) == parent["metrics"]["model_settings"]
    indices = control_indices(CASES["observation_trajectory"])
    assert [CONTROL_NAMES[index] for index in indices] == parent["metrics"]["controls"]
    response = Response(ocean, indices, config)
    assert response.steps == parent["metrics"]["steps"] == 360
    assert float(ocean.initial.variables.time) == parent["metrics"]["prepared_time_seconds"]
    point = jnp.zeros(len(indices), dtype=jnp.float64)
    direction = jnp.arange(1,len(indices)+1,dtype=jnp.float64)
    expected = np.asarray(original["detail"]["expected"])/1e-3
    report.update(point=np.asarray(point).tolist(), direction=np.asarray(direction).tolist(), reused_directional_derivative=expected.tolist())

    def values(z):
        return np.asarray(response.values(z))[..., :4*ocean.nz].reshape(-1)

    report["phase"] = "ordinary_baseline"
    save()
    baseline = np.asarray(previous["samples"][0]["baseline"])
    replay = values(point+1e-3*direction)-baseline
    report["original_update_replay_maximum_error"] = float(np.max(abs(replay-np.asarray(original["detail"]["actual"]))))
    save()
    assert np.array_equal(replay,np.asarray(original["detail"]["actual"])), "The archived ordinary update must replay bitwise before derivative reuse"
    for epsilon in (3e-6,1e-6,3e-7,1e-7,3e-8,1e-8):
        report["phase"] = f"paired_forward_{epsilon}"
        save()
        plus = values(point+epsilon*direction)
        delta = plus-baseline
        if epsilon == 1e-3:
            error = float(np.max(abs(delta-np.asarray(original["detail"]["actual"]))))
            report["original_update_replay_maximum_error"] = error
            save()
            assert np.allclose(delta,original["detail"]["actual"],rtol=1e-6,atol=1e-7), "Archived ordinary update did not replay closely enough to reuse its derivative"
        minus = values(point-epsilon*direction)
        secant = (plus-minus)/(2*epsilon)
        row = dict(epsilon=epsilon, plus=plus.tolist(),minus=minus.tolist(),baseline=baseline.tolist(), one_sided_remainder_norm=float(np.linalg.norm(delta-epsilon*expected)), central_derivative_relative_error=float(np.linalg.norm(secant-expected)/np.linalg.norm(expected)), original_prediction_tolerance_passed=bool(np.allclose(delta,epsilon*expected,rtol=original["detail"]["rtol"],atol=original["detail"]["atol"])), groups=[])
        for index,(actual,prediction) in enumerate(zip(secant.reshape(-1,ocean.nz),expected.reshape(-1,ocean.nz))):
            error,norm = float(np.linalg.norm(actual-prediction)),float(np.linalg.norm(prediction))
            row["groups"].append(dict(index=index,error=error,tangent_norm=norm,passed=bool(np.isfinite(actual).all() and error <= 2e-3*norm+1e-8)))
        row["all_groups_match"] = all(group["passed"] for group in row["groups"])
        report["samples"].append(row)
        save()
        if sum(item["all_groups_match"] for item in report["samples"]) >= 2:
            break
    report["remainder_orders"] = [float(np.log(a["one_sided_remainder_norm"]/b["one_sided_remainder_norm"])/np.log(a["epsilon"]/b["epsilon"])) for a,b in zip(report["samples"][:-1],report["samples"][1:])]
    report.update(status="measured",phase="complete",matching_derivative_scales=sum(row["all_groups_match"] for row in report["samples"]))
    save()
except Exception:
    report.update(status="error",error=traceback.format_exc())
    save()
    raise
