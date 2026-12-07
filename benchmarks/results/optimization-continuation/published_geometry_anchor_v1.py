"""Verify an existing array checkpoint payload across fresh processes."""

import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from published_directional_ordinary_v1 import read, write
from published_directional_v1 import ROOT
from published_inverse_ordinary_v1 import fixed_inputs


REPO = ROOT.parents[2]
PREFIX = "published-geometry-anchor-v1"
PAYLOAD = REPO / "build/optimization-published-anchor-v1/10.npz"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evidence(spec):
    regular = read("published-inverse-ordinary-v1-specification.json", spec["ordinary_specification_sha256"])
    decision = read(spec["published_decision"], spec["published_decision_sha256"])
    publication = read(spec["published_support"], spec["published_support_sha256"])
    assert publication["status"] == "verified_published_geometry_support_reconciliation"
    assert decision["status"] == "two_radius_derivative_excluded"
    source, _, _ = fixed_inputs(regular)
    raw_name = "published-inverse-ordinary-v1/result.json"
    raw = read(raw_name, decision["sources"][raw_name])
    return regular, source, raw, raw["paths"][spec["path"]]


def worker(spec, lane, output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from benchmarks.ad_demos.responses import Response
    from veros.checkpointing import CheckpointStore
    from veros.core.special import tdma_

    started = time.monotonic()
    regular, source, raw, path = evidence(spec)
    assert dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda") == source["runtime"]
    assert jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    assert raw["config"]["neutral_policy"] == "nonstable"
    report = dict(status="running", lane=lane, new_ocean_steps=0)
    write(output, report)
    ocean = ResearchOcean(dict(raw["config"], artifact_directory=str(output.parent)), CASES[regular["case"]])
    prepared = ocean.prepared
    report["setup_seconds"] = time.monotonic() - started

    def field_hashes(carry):
        return {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest() for name, value in carry.variables.items()}

    def check(carry, day):
        prepared.check_status(carry)
        expected = next(frame["field_digests"] for frame in path["boundaries"] if frame["day"] == day)
        assert field_hashes(carry) == expected
        assert int(carry.variables.itt) == day and len(expected) == 137
        return len(expected)

    def schema(leaves):
        return [[list(leaf.shape), np.dtype(leaf.dtype).str] for leaf in leaves]

    span = spec["target_day"] - spec["anchor_day"]
    assert span == spec["anchor_day"] == spec["budget"]["native_steps_per_worker"]
    if lane == "capture":
        stage = time.monotonic()
        response = Response(ocean, regular["control_indices"], ocean.config)
        initial, parameters = ocean.controls(response.full(jnp.asarray(path["controls"], dtype=jnp.float64)))
        prepared.check_status(initial)
        report["control_map_seconds"] = time.monotonic() - stage
        report["new_ocean_steps"] = span
        stage = time.monotonic()
        carry, _ = prepared.advance(initial, n_steps=span, parameters=parameters, final_only=True)
        report["anchor_bitwise_fields"] = check(carry, spec["anchor_day"])
        report["advance_seconds"] = time.monotonic() - stage
        report["restart_unmarked_changed_fields"] = sorted(
            name for name, value in carry.variables.items()
            if not ocean.sim.state.var_meta[name].write_to_restart
            and not np.array_equal(np.asarray(value), np.asarray(initial.variables.get(name)))
        )
        stage = time.monotonic()
        with CheckpointStore(carry, ram_checkpoints=0, disk_checkpoints=1, directory=output.parent) as store:
            store.save(spec["anchor_day"], carry, storage="disk")
            storage, path_to_payload, size = store._checkpoints[spec["anchor_day"]]
            assert storage == "disk" and size <= spec["budget"]["maximum_payload_bytes"]
            PAYLOAD.parent.mkdir()
            with path_to_payload.open("rb") as source_stream, PAYLOAD.open("xb") as target:
                shutil.copyfileobj(source_stream, target)
            assert sha256(PAYLOAD) == sha256(path_to_payload)
        assert not path_to_payload.exists()
        report.update(payload=dict(path=str(PAYLOAD.relative_to(REPO)), sha256=sha256(PAYLOAD), bytes=size),
                      schema=schema(jax.tree.leaves(carry)), variable_names=list(carry.variables.fields()),
                      parameters={name: float(value) for name, value in parameters.items()},
                      checkpoint_seconds=time.monotonic() - stage)
    else:
        capture = read(f"{PREFIX}-capture/result.json")
        stopped = read(f"{PREFIX}-capture-guard.json")
        assert capture["status"] == "matched_persistent_capture" and stopped.get("returncode", 0) == 0
        assert capture["specification_sha256"] == sha256(ROOT / f"{PREFIX}-specification.json")
        assert capture["producer_sha256"] == sha256(Path(__file__))
        stage = time.monotonic()
        assert PAYLOAD.stat().st_size == capture["payload"]["bytes"] and sha256(PAYLOAD) == capture["payload"]["sha256"]
        template = ocean.initial
        leaves, structure = jax.tree.flatten(template)
        assert list(template.variables.fields()) == capture["variable_names"]
        assert schema(leaves) == capture["schema"]
        with np.load(PAYLOAD, allow_pickle=False) as archive:
            keys = [f"leaf_{i}" for i in range(len(leaves))]
            assert archive.files == keys
            arrays = [archive[key] for key in keys]
            assert schema(arrays) == capture["schema"]
            anchor = jax.tree.unflatten(structure, [jax.device_put(value) for value in arrays])
        report["anchor_bitwise_fields"] = check(anchor, spec["anchor_day"])
        assert int(anchor.failure_code) == 0 and int(anchor.failed_iteration) == -1
        report["checkpoint_seconds"] = time.monotonic() - stage
        stage = time.monotonic()
        report["new_ocean_steps"] = span
        final, _ = prepared.advance(anchor, n_steps=span, parameters=capture["parameters"], final_only=True)
        report["target_bitwise_fields"] = check(final, spec["target_day"])
        report["advance_seconds"] = time.monotonic() - stage
        report["payload"] = capture["payload"]
    report.update(status="matched_persistent_capture" if lane == "capture" else "matched_fresh_process_replay",
                  producer_sha256=sha256(Path(__file__)), specification_sha256=sha256(ROOT / f"{PREFIX}-specification.json"),
                  seconds=time.monotonic() - started)
    write(output, report)


def launch(spec, lane, checkout, assets):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    _, source, _, _ = evidence(spec)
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
    output = ROOT / f"{PREFIX}-{lane}" / "result.json"
    destination = ROOT / f"{PREFIX}-{lane}-guard.json"
    assert not destination.exists()
    output.parent.mkdir()
    command = [sys.executable, str(Path(__file__)), "--worker", lane, str(output)]
    report = guarded(command, destination, timeout=budget["timeout_seconds_per_worker"],
                     memory_mib=budget["process_memory_mib"], reserve_mib=budget["reserve_mib"])
    report.update(command=command, public_head=head, admission_free_gpu_mib=free, gpu_extension_sha256=sha256(extension))
    write(destination, report)
    print(report, flush=True)


if __name__ == "__main__":
    specification = read(f"{PREFIX}-specification.json")
    assert sha256(Path(__file__)) == specification["producer_sha256"]
    if sys.argv[1] == "--worker":
        worker(specification, sys.argv[2], Path(sys.argv[3]))
    else:
        assert sys.argv[1] in ("capture", "restore")
        launch(specification, sys.argv[1], *(Path(arg).resolve(strict=True) for arg in sys.argv[2:]))
