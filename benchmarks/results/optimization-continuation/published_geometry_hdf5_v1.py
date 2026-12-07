"""Compare standard restart with an exact carried-state reference."""

import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from published_directional_ordinary_v1 import read, write
from published_geometry_anchor_v1 import ROOT, REPO, PAYLOAD, evidence as anchor_evidence, sha256


PREFIX = "published-geometry-hdf5-v1"
RESTART_PATH = REPO / "build/optimization-published-anchor-v1/restart-day10.h5"


def inputs(spec):
    anchor = read(spec["anchor"], spec["anchor_sha256"])
    assert anchor["status"] == "verified_fresh_process_geometry_anchor"
    source_name = "published-geometry-anchor-v1-specification.json"
    anchor_spec = read(source_name, anchor["sources"][source_name])
    capture_name = "published-geometry-anchor-v1-capture/result.json"
    capture = read(capture_name, anchor["sources"][capture_name])
    assert capture["payload"] == anchor["payload"]
    return anchor, anchor_spec, capture, anchor_evidence(anchor_spec)


def worker(spec, output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import h5py
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from benchmarks.ad_demos.responses import Response
    from veros import restart, runtime_settings
    from veros.core.special import tdma_

    started = time.monotonic()
    anchor, anchor_spec, capture, (regular, source, raw, path) = inputs(spec)
    runtime = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert runtime == source["runtime"] and jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    assert runtime_settings.diskless_mode and not runtime_settings.force_overwrite
    assert not RESTART_PATH.exists()
    report = dict(status="running", new_ocean_steps=0, runtime=runtime, phase="setup")
    write(output, report)
    ocean = ResearchOcean(dict(raw["config"], artifact_directory=str(output.parent)), CASES[regular["case"]])
    prepared = ocean.prepared
    response = Response(ocean, regular["control_indices"], ocean.config)
    initial, parameters = ocean.controls(response.full(jnp.asarray(path["controls"], dtype=jnp.float64)))
    assert {name: float(value) for name, value in parameters.items()} == capture["parameters"]
    prepared.check_status(initial)
    report["setup_and_controls_seconds"] = time.monotonic() - started

    def field_hashes(carry):
        return {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest() for name, value in carry.variables.items()}

    assert PAYLOAD.stat().st_size == anchor["payload"]["bytes"] and sha256(PAYLOAD) == anchor["payload"]["sha256"]
    leaves, structure = jax.tree.flatten(initial)
    assert list(initial.variables.fields()) == capture["variable_names"]
    assert [[list(leaf.shape), np.dtype(leaf.dtype).str] for leaf in leaves] == capture["schema"]
    with np.load(PAYLOAD, allow_pickle=False) as archive:
        arrays = [archive[f"leaf_{i}"] for i in range(len(leaves))]
        assert [[list(array.shape), array.dtype.str] for array in arrays] == capture["schema"]
        checkpoint = jax.tree.unflatten(structure, [jax.device_put(value) for value in arrays])
    expected = {frame["day"]: frame["field_digests"] for frame in path["boundaries"]}
    anchor_day, target_day = anchor_spec["anchor_day"], anchor_spec["target_day"]
    assert field_hashes(checkpoint) == expected[anchor_day]
    assert int(checkpoint.variables.itt) == anchor_day
    prepared.check_status(checkpoint)
    state = ocean.sim.state
    marked = sorted(name for name, meta in state.var_meta.items() if meta.active and meta.write_to_restart)
    settings = state.settings
    original_input, original_output = settings.restart_input_filename, settings.restart_output_filename
    prepared.install(checkpoint, state)
    with settings.unlock():
        settings.restart_output_filename = str(RESTART_PATH)
    try:
        # Match the existing restart integration test: only enable disk output around the standard writer.
        object.__setattr__(runtime_settings, "diskless_mode", False)
        stage = time.monotonic()
        restart.write_restart(state, force=True)
        report["hdf5_write_seconds"] = time.monotonic() - stage
    finally:
        object.__setattr__(runtime_settings, "diskless_mode", True)
        with settings.unlock():
            settings.restart_output_filename = original_output
    with h5py.File(RESTART_PATH, "r") as file:
        assert sorted(file["core"]) == marked
        hdf5_groups = sorted(file)
    size = RESTART_PATH.stat().st_size
    assert 0 < size <= spec["budget"]["maximum_payload_bytes"]
    report.update(phase="hdf5_read", hdf5=dict(path=str(RESTART_PATH.relative_to(REPO)),
                  bytes=size, sha256=sha256(RESTART_PATH), marked_core_fields=marked, groups=hdf5_groups))
    write(output, report)
    prepared.install(initial, state)
    assert field_hashes(prepared.pack(state)) == field_hashes(initial)
    with settings.unlock():
        settings.restart_input_filename = str(RESTART_PATH)
    stage = time.monotonic()
    try:
        restart.read_restart(state)
    finally:
        with settings.unlock():
            settings.restart_input_filename = original_input
    carry = prepared.pack(state)
    report["hdf5_read_seconds"] = time.monotonic() - stage
    assert int(carry.variables.itt) == anchor_day and float(carry.variables.time) == float(checkpoint.variables.time)
    report["day10_hashes"] = field_hashes(carry)
    report["day10_marked_mismatches"] = [name for name in marked if report["day10_hashes"][name] != expected[anchor_day][name]]
    report["phase"] = "advance"
    write(output, report)
    del checkpoint, initial
    stage = time.monotonic()
    for day in range(anchor_day + 1, target_day + 1):
        assert report["new_ocean_steps"] < spec["budget"]["native_steps"]
        carry, _ = prepared.step(carry, parameters=parameters)
        report["new_ocean_steps"] += 1
        report["last_day"] = day
        report["failure_code"] = int(carry.failure_code)
        if report["failure_code"]:
            report["failed_iteration"] = int(carry.failed_iteration)
            break
    report["advance_seconds"] = time.monotonic() - stage
    if report["failure_code"] == 0:
        assert int(carry.variables.itt) == target_day
        report["day20_hashes"] = field_hashes(carry)
    report.update(status="completed_hdf5_comparison", producer_sha256=sha256(Path(__file__)),
                  specification_sha256=sha256(ROOT / f"{PREFIX}-specification.json"), seconds=time.monotonic()-started)
    write(output, report)


def launch(spec, checkout, assets):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    _, _, _, (_, source, _, _) = inputs(spec)
    budget = spec["budget"]
    head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    assert head == source["published_research_head"]
    assert not subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain"], text=True)
    (extension,) = (checkout / "veros/core/special").glob("tdma_cuda_*.so")
    assert sha256(extension) == source["gpu_extension_sha256"]
    assert all(sha256(assets / name) == digest for name, digest in source["inputs"].items())
    assert psutil.virtual_memory().available / 2**20 >= budget["process_memory_mib"] + budget["reserve_mib"]
    free = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True))
    assert free >= budget["minimum_free_gpu_mib"]
    pids = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    for pid in pids.split():
        try:
            args = psutil.Process(int(pid)).cmdline()
        except psutil.NoSuchProcess:
            continue
        assert all("veros" not in arg and "optimization-continuation" not in arg for arg in args), pid
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    os.chdir(checkout)
    os.environ.update(
        VEROS_ASSET_DIR=str(assets), VEROS_USE_SPECIAL_TDMA="1", JAX_PLATFORMS="cuda,cpu",
        JAX_ENABLE_COMPILATION_CACHE="false",
        XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=str(budget["jax_gpu_memory_fraction"]),
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2",
        MALLOC_TRIM_THRESHOLD_="65536", PYTHONPATH=str(checkout),
    )
    output = ROOT / PREFIX / "result.json"
    destination = ROOT / f"{PREFIX}-guard.json"
    assert not destination.exists()
    output.parent.mkdir()
    command = [sys.executable, str(Path(__file__)), "--worker", str(output)]
    report = guarded(command, destination, timeout=budget["timeout_seconds"],
                     memory_mib=budget["process_memory_mib"], reserve_mib=budget["reserve_mib"])
    report.update(command=command, public_head=head, admission_free_gpu_mib=free, gpu_extension_sha256=sha256(extension))
    write(destination, report)
    print(report, flush=True)


if __name__ == "__main__":
    specification = read(f"{PREFIX}-specification.json")
    assert sha256(Path(__file__)) == specification["producer_sha256"]
    if sys.argv[1] == "--worker":
        worker(specification, Path(sys.argv[2]))
    else:
        launch(specification, *(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
