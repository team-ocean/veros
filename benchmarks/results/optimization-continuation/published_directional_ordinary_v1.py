"""Verify the second prespecified radius using only ordinary ocean steps."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from published_directional_v1 import ROOT, TOPOLOGY, sha256


def read(name, digest=None):
    path = ROOT / name
    if digest is not None:
        assert sha256(path) == digest, name
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def frozen_inputs(spec):
    original = read(spec["directional_spec"], spec["directional_spec_sha256"])
    previous = read(spec["products"], spec["products_sha256"])
    original_guard = read(spec["products_guard"], spec["products_guard_sha256"])
    assert previous["producer_sha256"] == original["producer_sha256"]
    assert original_guard["status"] == "resource_stop" and original_guard["stop_reason"] == "timeout"
    assert previous["phase"] == "ordinary_differences" and previous["new_ocean_steps"] == 6
    assert previous["transpose_matches"] and len(previous["scales"]) == 1
    assert previous["scales"][0]["scale"] == original["scales"][0]
    assert spec["scale"] == original["scales"][1]
    return original, previous, original_guard


def worker(spec, output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros.checkpointing import CheckpointedIntegrator
    from veros.core.special import tdma_

    assert jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    original, _, _ = frozen_inputs(spec)
    localization = read(original["localization"], original["localization_sha256"])
    window = next(row["arrays"] for row in localization["windows"] if row["start"] == 0)
    assert sha256(Path(window["path"])) == window["sha256"]
    decision = read(original["cache_decision"], original["cache_decision_sha256"])
    reference = read(decision["warm"]["result"], decision["warm"]["sha256"])
    config = dict(reference["config"], artifact_directory=str(output.parent))
    started = time.monotonic()
    report = dict(status="running", new_ocean_steps=0, scale=spec["scale"], signs={},
                  producer_sha256=sha256(Path(__file__)))

    def save(phase, **data):
        report.update(data, phase=phase, seconds=time.monotonic() - started)
        write(output, report)

    def topology(carry):
        return {name: np.asarray(carry.variables.get(name)).tobytes() for name in TOPOLOGY}

    save("setup")
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    prepared = ocean.prepared
    driver = CheckpointedIntegrator(prepared, terminal_objective=lambda carry: jnp.asarray(0.0))
    zero_controls = jnp.zeros(16, dtype=jnp.float64)
    direction = zero_controls.at[12:16].set(jnp.asarray(localization["direction"], dtype=jnp.float64))
    initial, params = ocean.controls(zero_controls)
    params = prepared.validate_parameters(params)
    prepared.check_status(initial)
    initial_topology = topology(initial)
    ordinary = driver._forward(initial, params, {})[0]
    prepared.check_status(ordinary)
    report["new_ocean_steps"] += 1
    hashes = {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest()
              for name, value in ordinary.variables.items()}
    assert hashes == reference["ordinary_replay_variable_hashes"] and len(hashes) == 137
    final_topology = topology(ordinary)
    fields = {name: np.asarray(value) for name, value in ordinary.variables.items()
              if np.issubdtype(value.dtype, np.floating)}
    assert len(fields) == 124
    with np.load(window["path"], allow_pickle=False) as archive:
        weights = {name: archive["terminal_" + name].astype(np.longdouble) for name in fields}
    assert all(value.shape == fields[name].shape and np.isfinite(value).all() for name, value in weights.items())
    save("baseline", bitwise_replay_fields=len(hashes), floating_fields=len(fields))

    for sign, label in ((1, "plus"), (-1, "minus")):
        candidate, physical = ocean.controls(sign * spec["scale"] * direction)
        prepared.check_status(candidate)
        assert topology(candidate) == initial_topology
        assert all(np.array_equal(params[name], physical[name]) for name in params)
        final = driver._forward(candidate, params, {})[0]
        prepared.check_status(final)
        report["new_ocean_steps"] += 1
        assert report["new_ocean_steps"] <= spec["budget"]["native_steps"]
        assert topology(final) == final_topology
        terms = {}
        for name, value in fields.items():
            difference = np.asarray(final.variables.get(name), dtype=np.longdouble) - value
            assert np.isfinite(difference).all(), name
            terms[name] = np.sum(difference * weights[name], dtype=np.longdouble)
        delta = np.sum(list(terms.values()), dtype=np.longdouble)
        report["signs"][label] = dict(delta=str(delta), terms={name: str(value) for name, value in terms.items()},
                                      fixed_topology=sorted(initial_topology), unchanged_parameters=sorted(params))
        save(label)
    save("complete", status="completed", gpu_allocator=jax.devices("gpu")[0].memory_stats())


def launch(spec, checkout, assets):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    original, _, original_guard = frozen_inputs(spec)
    recovery = read("published-reverse-cache-v2-specification.json", original["cache_recovery_sha256"])
    profile = read(recovery["extends"], recovery["extends_sha256"])
    inputs = read(profile["input_specification"], profile["input_specification_sha256"])
    budget = spec["budget"]
    assert checkout.is_dir() and assets.is_dir()
    assert subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip() == inputs["published_research_head"]
    assert original_guard["public_head"] == inputs["published_research_head"]
    assert not subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain"], text=True)
    (extension,) = (checkout / "veros/core/special").glob("tdma_cuda_*.so")
    assert sha256(extension) == inputs["gpu_extension_sha256"]
    assert all(sha256(assets / name) == digest for name, digest in inputs["inputs"].items())
    assert psutil.virtual_memory().available / 2**20 >= budget["process_memory_mib"] + budget["reserve_mib"]
    free = int(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True))
    assert free >= budget["minimum_free_gpu_mib"]
    pids = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    for pid in pids.split():
        try:
            cmdline = psutil.Process(int(pid)).cmdline()
        except psutil.NoSuchProcess:
            continue
        assert all("veros" not in arg and "optimization-continuation" not in arg for arg in cmdline), pid
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    os.chdir(checkout)
    os.environ.update(
        VEROS_ASSET_DIR=str(assets),
        VEROS_USE_SPECIAL_TDMA="1",
        JAX_PLATFORMS="cuda,cpu",
        JAX_ENABLE_COMPILATION_CACHE="false",
        XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        XLA_PYTHON_CLIENT_MEM_FRACTION=str(budget["jax_gpu_memory_fraction"]),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MALLOC_ARENA_MAX="2",
        MALLOC_TRIM_THRESHOLD_="65536",
        PYTHONPATH=str(checkout),
    )
    output = ROOT / "published-directional-ordinary-v1" / "result.json"
    destination = ROOT / "published-directional-ordinary-v1-guard.json"
    assert not destination.exists()
    output.parent.mkdir()
    command = [sys.executable, str(Path(__file__)), "--worker", str(output)]
    report = guarded(command, destination, timeout=budget["timeout_seconds"],
                     memory_mib=budget["process_memory_mib"], reserve_mib=budget["reserve_mib"])
    report.update(command=command, admission_free_gpu_mib=free, public_head=inputs["published_research_head"],
                  gpu_extension_sha256=sha256(extension))
    write(destination, report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    specification = read("published-directional-ordinary-v1-specification.json")
    assert sha256(Path(__file__)) == specification["producer_sha256"]
    if sys.argv[1] == "--worker":
        worker(specification, Path(sys.argv[2]))
    else:
        launch(specification, *(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
