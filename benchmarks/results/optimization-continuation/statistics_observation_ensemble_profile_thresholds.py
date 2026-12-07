"""Verify archived-source forward replay and profile one missing posterior climate."""

from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
import traceback
import zipfile

repository = Path.cwd()
root = Path(__file__).resolve().parent
parent_path = root / "statistics-observation/result.json"
plan_path = root / "statistics-observation-ensemble-plan.json"
parent, plan = (json.loads(path.read_text()) for path in (parent_path, plan_path))
assert plan["status"] == "passed" and plan["exact_control_prefix"]
assert plan["parents"][0]["sha256"] == hashlib.sha256(parent_path.read_bytes()).hexdigest()
arrays_path = Path(plan["arrays"]["path"])
assert hashlib.sha256(arrays_path.read_bytes()).hexdigest() == plan["arrays"]["sha256"]
directory = root / "statistics-observation-ensemble-profile-thresholds"
assert not directory.exists()
directory.mkdir()
physics = directory / "physics"
manifest = parent["provenance"]["source_sha256"]
archive_path = Path(parent["provenance"]["source_snapshot"])
with zipfile.ZipFile(archive_path) as archive:
    assert set(archive.namelist()) == set(manifest)
    for name, digest in manifest.items():
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        raw = archive.read(name)
        assert hashlib.sha256(raw).hexdigest() == digest
        path = physics / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
native = {}
for name, digest in parent["provenance"]["native_extensions"].items():
    current = repository / name
    assert hashlib.sha256(current.read_bytes()).hexdigest() == digest, name
    path = physics / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(current)
    native[name] = digest
sys.path.insert(0, str(physics))
try:
    import mpi4py

    mpi4py.rc.initialize = False
except ImportError:
    pass
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
import veros
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.research import control_indices
from benchmarks.ad_demos.matrix import CASES

assert Path(veros.__file__).is_relative_to(physics)
versions = {name: importlib.metadata.version(name) for name in ("jax", "jaxlib", "numpy", "scipy", "mpi4jax")}
assert all(version == parent["provenance"]["versions"][name] for name, version in versions.items())
assert all(hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest for name, digest in manifest.items())
output = directory / "result.json"
started = time.perf_counter()
config = dict(parent["config"], artifact_directory=str(directory))
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[
        dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (parent_path, plan_path)
    ],
    frozen_source_archive=dict(path=str(archive_path), sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest()),
    frozen_source_directory=str(physics),
    source_sha256=manifest,
    native_extensions=native,
    versions=versions,
    python=sys.version,
    executable=sys.executable,
    platform=platform.platform(),
    affinity=sorted(os.sched_getaffinity(0)),
    completed_case=False,
    new_ad_products=False,
    evaluations=[],
    scope="Exact archived numerical source/runtime replay for the original unfinished observation_statistics "
    "case. Recompute one retained posterior climate to verify source/input parity and measure a first "
    "missing climate. No state solve, derivative or sensor selection is repeated. This supports the "
    "original recorded-source case only, not acceptance of every current source or global statistics.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    with np.load(arrays_path) as archive:
        controls = archive["controls"].copy()
        retained = archive["retained_statistics"].copy()
    case = CASES["observation_statistics"]
    ocean = ResearchOcean(config, case)
    response = Response(ocean, control_indices(case), config)
    assert dict(ocean.sim.state.settings.items()) == parent["metrics"]["model_settings"]
    original_rows = [row for row in parent["forward_evaluations"] if row["seed"] == 71 and row["doubled"]]
    assert parent["metrics"]["climate_event_thresholds"] == original_rows[0]["thresholds"]
    response.thresholds = jnp.asarray(parent["metrics"]["climate_event_thresholds"])
    assert np.array_equal(response.thresholds, original_rows[0]["thresholds"])
    assert response.window_steps == original_rows[0]["window_steps"]
    assert response.burnin_steps == original_rows[0]["burnin_steps"]
    assert response.windows * 2 == original_rows[0]["n_windows"]
    for index in (0, 9):
        evaluation = dict(index=index, status="running")
        report["evaluations"].append(evaluation)
        save()
        begin = time.perf_counter()
        statistics = np.asarray(response.forward_statistics(jnp.asarray(controls[index]), seed=71, doubled=True))
        evaluation.update(status="completed", seconds=time.perf_counter() - begin, statistics=statistics.tolist())
        assert np.isfinite(statistics).all()
        if index == 0:
            difference = float(np.max(abs(statistics - retained[0])))
            assert np.allclose(statistics, retained[0], rtol=1e-11, atol=1e-11), difference
            evaluation.update(
                prefix_replay_passed=True,
                maximum_difference=difference,
                exact=bool(np.array_equal(statistics, retained[0])),
            )
        save()
        print(json.dumps(dict(index=index, seconds=evaluation["seconds"])), flush=True)
    report["status"] = "passed"
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
