"""Verify direct fraction reconstruction through the standard restart reader."""

import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

from published_directional_ordinary_v1 import read, write
from published_geometry_hdf5_split_v1 import inputs as split_inputs
from published_geometry_hdf5_v1 import RESTART_PATH, ROOT, sha256


PREFIX = "published-geometry-hdf5-exact-v1"
REPO = ROOT.parents[2]


def references(spec):
    split = read("published-geometry-hdf5-split-v1-specification.json", spec["split_sha256"])
    return split_inputs(split)


def worker(spec, output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from benchmarks.ad_demos.responses import Response
    from veros import restart
    from veros.core.special import tdma_cuda_

    started = time.monotonic()
    parent, standard, (_, anchor_spec, capture, (regular, source, raw, path)) = references(spec)
    runtime = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert runtime == source["runtime"] and jax.default_backend() == "gpu"
    assert sha256(Path(tdma_cuda_.__file__)) == source["gpu_extension_sha256"]
    assert sha256(RESTART_PATH) == parent["hdf5"]["sha256"]
    for name, hashes in spec["production_sources"].items():
        assert sha256(Path(name)) == hashes["candidate"]
    ocean = ResearchOcean(dict(raw["config"], artifact_directory=str(output.parent)), CASES[regular["case"]])
    prepared = ocean.prepared
    response = Response(ocean, regular["control_indices"], ocean.config)
    initial, parameters = ocean.controls(response.full(jnp.asarray(path["controls"], dtype=jnp.float64)))
    assert {name: float(value) for name, value in parameters.items()} == capture["parameters"]
    state = ocean.sim.state
    prepared.install(initial, state)
    with state.settings.unlock():
        original_filename = state.settings.restart_input_filename
        state.settings.restart_input_filename = str(RESTART_PATH)
    try:
        restart.read_restart(state)
    finally:
        with state.settings.unlock():
            state.settings.restart_input_filename = original_filename
    carry = prepared.pack(state)
    expected = {frame["day"]: frame["field_digests"] for frame in path["boundaries"]}
    start, stop = anchor_spec["anchor_day"], anchor_spec["target_day"]
    geometry = sorted(parent["anchor_mismatches_in_written_fields"] + parent["additional_unmarked_fields_differing_after_read"])

    def field_hashes(value):
        return {name: hashlib.sha256(np.ascontiguousarray(array)).hexdigest() for name, array in value.variables.items()}

    restored = field_hashes(carry)
    assert len(geometry) == 8
    assert all(restored[name] == (expected[start][name] if name in geometry else standard["day10_hashes"][name])
               for name in restored)
    report = dict(status="verified_geometry_restart", phase="restored", hdf5_sha256=sha256(RESTART_PATH),
                  geometry=geometry, restored_hashes=restored, new_ocean_steps=0)
    write(output, report)
    assert stop - start == spec["budget"]["native_steps"]
    for day in range(start + 1, stop + 1):
        carry, _ = prepared.step(carry, parameters=parameters)
        prepared.check_status(carry)
        assert int(carry.variables.itt) == day
        report["new_ocean_steps"] += 1
    final = field_hashes(carry)
    assert final == expected[stop]
    report.update(status="verified_native_hdf5_endpoint", phase="complete", final_hashes=final, runtime=runtime,
                  original_hdf5_record_unchanged=sha256(RESTART_PATH) == parent["hdf5"]["sha256"], new_ocean_products=0,
                  producer_sha256=sha256(Path(__file__)), specification_sha256=sha256(ROOT / f"{PREFIX}-specification.json"),
                  seconds=time.monotonic() - started)
    write(output, report)


def launch(spec, checkout, assets):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    _, _, (_, _, _, (_, source, _, _)) = references(spec)
    head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    assert head == source["published_research_head"]
    assert not subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain"], text=True)
    (extension,) = (checkout / "veros/core/special").glob("tdma_cuda_*.so")
    assert sha256(extension) == source["gpu_extension_sha256"]
    assert all(sha256(assets / name) == digest for name, digest in source["inputs"].items())
    budget = spec["budget"]
    assert psutil.virtual_memory().available / 2**20 >= budget["process_memory_mib"] + budget["reserve_mib"]
    free = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True))
    assert free >= 7000
    for pid in subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).split():
        try:
            args = psutil.Process(int(pid)).cmdline()
        except psutil.NoSuchProcess:
            continue
        assert all("veros" not in arg and "optimization-continuation" not in arg for arg in args), pid

    result = ROOT / PREFIX / "native.json"
    guard = ROOT / f"{PREFIX}-guard.json"
    assert not any(path.exists() for path in (result.parent, guard))
    result.parent.mkdir()
    with tempfile.TemporaryDirectory(prefix="veros-exact-hdf5-") as directory:
        candidate = Path(directory)
        for package in ("veros", "benchmarks"):
            shutil.copytree(checkout / package, candidate / package, ignore=shutil.ignore_patterns("__pycache__"))
        for name, hashes in spec["production_sources"].items():
            assert sha256(candidate / name) == hashes["original"]
            assert sha256(REPO / name) == hashes["candidate"]
            shutil.copyfile(REPO / name, candidate / name)
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
        os.environ.update(
            PYTHONPATH=str(candidate), VEROS_ASSET_DIR=str(assets), VEROS_USE_SPECIAL_TDMA="1",
            JAX_PLATFORMS="cuda,cpu", JAX_ENABLE_COMPILATION_CACHE="false",
            XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1",
            XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.45",
            OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2", MALLOC_TRIM_THRESHOLD_="65536",
        )
        cwd = Path.cwd()
        try:
            os.chdir(candidate)
            command = [sys.executable, str(Path(__file__)), "--worker", str(result)]
            measured = guarded(command, guard, timeout=budget["timeout_seconds"],
                               memory_mib=budget["process_memory_mib"], reserve_mib=budget["reserve_mib"])
        finally:
            os.chdir(cwd)
    measured.update(base_head=head, gpu_extension_sha256=sha256(extension), admission_free_gpu_mib=free)
    write(guard, measured)
    print(measured, flush=True)


if __name__ == "__main__":
    spec = read(f"{PREFIX}-specification.json")
    assert sha256(Path(__file__)) == spec["producer_sha256"]
    if sys.argv[1] == "--worker":
        worker(spec, Path(sys.argv[2]))
    else:
        launch(spec, *(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
