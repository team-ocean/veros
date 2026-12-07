"""Test a cached full-carry CUDA reverse with separated terminal tracer seeds."""

import ctypes
import gc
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
from published_geometry_anchor_v1 import ROOT, sha256


PREFIX = "published-reverse-tracer-seeds-v2"


def evidence(spec):
    prior = read(spec["cache_decision"], spec["cache_decision_sha256"])
    warm = read(prior["warm"]["result"], prior["warm"]["sha256"])
    manifest = read(spec["manifest"], spec["manifest_sha256"])
    original = read(spec["original"], spec["original_sha256"])
    assert warm["status"] == "passed" and warm["reverse_compiler_options"] is None
    assert prior["seed"]["cache_key"] == manifest["cache_key"] and prior["seed"]["sha256"] == manifest["sha256"]
    assert prior["commit"] == original["published_research_head"]
    return prior, warm, manifest, original


def worker(spec, output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    from jax._src import compiler
    import numpy as np
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros.checkpointing import BinomialSchedule, CheckpointedIntegrator
    from veros.core.special import tdma_, tdma_cuda_

    started = time.monotonic()
    prior, warm, manifest, original = evidence(spec)
    runtime = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert runtime == original["runtime"] and jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    assert sha256(Path(tdma_cuda_.__file__)) == original["gpu_extension_sha256"]
    entry = Path(os.environ["JAX_COMPILATION_CACHE_DIR"]) / (manifest["cache_key"] + "-cache")
    assert entry.stat().st_size == manifest["bytes"] and sha256(entry) == manifest["sha256"]
    report = dict(status="running", phase="setup", runtime=runtime, new_forward_steps=0, new_reverse_calls=0,
                  cache_hits=[], denied_cold_reverse_compiles=0, lanes={})
    write(output, report)
    config = dict(warm["config"], artifact_directory=str(output.parent), xla_flags=os.environ["XLA_FLAGS"])
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    prepared = ocean.prepared
    initial, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    parameters = prepared.validate_parameters(parameters)
    driver = CheckpointedIntegrator(prepared, terminal_objective=lambda carry: jnp.asarray(0.0))
    driver._memory_analysis = lambda *args: None

    def field_hashes(carry):
        return {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest() for name, value in carry.variables.items()}

    ordinary = driver._forward(initial, parameters, {})[0]
    prepared.check_status(ordinary)
    report["new_forward_steps"] = 1
    expected_hashes = warm["ordinary_variable_hashes"]
    assert field_hashes(ordinary) == expected_hashes and len(expected_hashes) == 137
    assert driver._forward._cache_size() == 1
    report["ordinary_variable_hashes"] = expected_hashes
    zero = jax.tree.map(lambda value: jnp.zeros_like(value) if np.issubdtype(value.dtype, np.floating)
                        else np.zeros(value.shape, dtype=jax.dtypes.float0), initial)
    shape = initial.variables.temp.shape
    phase = np.arange(np.prod(shape)).reshape(shape) / 17
    temp, salt = np.cos(phase), np.sin(phase)
    seeds = dict(mixed=prepared.replace_variables(zero, temp=jnp.asarray(temp), salt=jnp.asarray(salt)),
                 temperature=prepared.replace_variables(zero, temp=jnp.asarray(temp)),
                 salinity=prepared.replace_variables(zero, salt=jnp.asarray(salt)))
    controls = tuple(tuple(item) for item in spec["columns"])
    history, final_slot = int(initial.variables.taum1), int(initial.variables.taup1)
    assert int(ordinary.variables.tau) == final_slot and history == 0
    plain_seeds = dict(mixed=(temp, salt), temperature=(temp, np.zeros_like(salt)), salinity=(np.zeros_like(temp), salt))
    local_seeds = np.asarray([[[values[t][x, y, :, final_slot] for t in range(2)] for x, y in controls]
                              for values in plain_seeds.values()])
    vs = ordinary.variables
    fields = {name: np.asarray([vs.get(name)[x, y] for x, y in controls]) for name in ("hfacT", "maskT", "kbot", "K_33", "kappaH")}
    fields.update(dzt=np.asarray(vs.dzt), dzw=np.asarray(vs.dzw), seeds=local_seeds,
                  controls=np.asarray(controls), slots=np.asarray([history, final_slot]))
    dt, ab = float(ocean.sim.state.settings.dt_tracer), float(ocean.sim.state.settings.AB_eps)
    assert dt == spec["dt_tracer"] and ab == spec["adams_bashforth_epsilon"]
    dense = np.zeros_like(local_seeds)
    for column, kbot in enumerate(fields["kbot"]):
        bottom = int(kbot) - 1
        wet = fields["maskT"][column]
        np.testing.assert_array_equal(wet, np.arange(len(wet)) >= bottom)
        widths = fields["dzt"][wet] * fields["hfacT"][column, wet]
        stages = []
        for key in ("K_33", "kappaH"):
            flux = dt * fields[key][column, bottom:-1] / fields["dzw"][bottom:-1]
            lower = -flux / widths[1:]
            upper = -flux / widths[:-1]
            diag = np.ones_like(widths)
            diag[:-1] -= upper
            diag[1:] -= lower
            stages.append(np.diag(diag) + np.diag(lower, -1) + np.diag(upper, 1))
        wet_seeds = local_seeds[:, column][..., wet]
        rhs = wet_seeds.reshape(-1, wet.sum()).T
        solution = np.linalg.solve(stages[0].T, np.linalg.solve(stages[1].T, rhs))
        dense[:, column][..., wet] = (-(0.5 + ab) * dt * solution.T).reshape(wet_seeds.shape)
    for row in warm["samples"]:
        tracer = ("dtemp", "dsalt").index(row["field"])
        x, y, z, _ = row["index"]
        np.testing.assert_allclose(dense[0, controls.index((x, y)), tracer, z], row["independent_dense_transpose"],
                                   rtol=spec["rtol"], atol=spec["atol"])
    data_path = output.with_name("dense-inputs.npz")
    with data_path.open("xb") as stream:
        np.savez_compressed(stream, **fields, dense=dense)
    report.update(phase="dense_reference_ready", dense_payload_sha256=sha256(data_path), verified_wet_levels=fields["maskT"].sum(1).tolist())
    write(output, report)
    del ordinary, vs, zero
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    read_cache = compiler._cache_read
    compile_and_load = compiler.backend_compile_and_load

    def tracked_cache_read(module, key, *args):
        if module != "jit_reverse":
            return read_cache(module, key, *args)
        assert key == manifest["cache_key"] and not report["cache_hits"]
        before = time.monotonic()
        executable, prior_time = read_cache(module, key, *args)
        assert executable is not None, "Missing frozen reverse executable"
        report["cache_hits"].append(dict(key=key, load_seconds=time.monotonic() - before, cached_compile_seconds=prior_time))
        write(output, report)
        return executable, prior_time

    def no_reverse_compile(backend, computation, *args, **kwargs):
        if str(computation.operation.attributes["sym_name"]) == '"jit_reverse"':
            report["denied_cold_reverse_compiles"] += 1
            write(output, report)
            raise RuntimeError("Unexpected reverse compile after cache admission")
        return compile_and_load(backend, computation, *args, **kwargs)

    compiler._cache_read = tracked_cache_read
    compiler.backend_compile_and_load = no_reverse_compile
    report["phase"] = "reverse"
    for lane, seed in seeds.items():
        lane_started = time.monotonic()
        result = driver.value_and_grad(initial, n_steps=1, schedule=BinomialSchedule(1, ram_checkpoints=1),
                                       parameters=parameters, terminal_cotangent=seed)
        stats = result.statistics
        report["new_reverse_calls"] += stats["reverse_steps"]
        report["new_forward_steps"] += stats["forward_steps"] + stats["recomputed_steps"]
        assert report["new_forward_steps"] <= spec["budget"]["maximum_forward_steps"]
        assert report["new_reverse_calls"] <= spec["budget"]["maximum_reverse_calls"]
        prepared.check_status(result.final)
        assert field_hashes(result.final) == expected_hashes and stats["forward_signatures"] == 1
        assert len(report["cache_hits"]) == 1 and report["denied_cold_reverse_compiles"] == 0
        native = np.asarray([[result.gradient.variables.get(name)[x, y, :, history] for name in ("dtemp", "dsalt")]
                             for x, y in controls])
        assert np.isfinite(native).all()
        ix = list(seeds).index(lane)
        wet = np.broadcast_to(fields["maskT"][:, None, :], native.shape)
        report["lanes"][lane] = dict(native=native.tolist(), replay_fields=len(expected_hashes), reverse_wrapper_cache_size=driver._reverse._cache_size(),
                                     wet_comparisons=int(wet.sum()), seconds=time.monotonic() - lane_started,
                                     passed=bool(np.allclose(native[wet], dense[ix][wet], rtol=spec["rtol"], atol=spec["atol"])))
        write(output, report)
        del result
    assert sha256(entry) == manifest["sha256"]
    report.update(status="completed_tracer_seed_comparison", phase="complete", seconds=time.monotonic() - started,
                  specification_sha256=sha256(ROOT / f"{PREFIX}-specification.json"), producer_sha256=sha256(Path(__file__)),
                  cache_entry_sha256=manifest["sha256"])
    write(output, report)


def launch(spec, checkout, assets):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    prior, _, manifest, original = evidence(spec)
    budget = spec["budget"]
    cache_profile = read(spec["cache_profile"], spec["cache_profile_sha256"])
    filelock = Path(cache_profile["filelock_module_path"]).resolve(strict=True)
    fingerprint = hashlib.sha256()
    for path in sorted(filelock.rglob("*.py")):
        fingerprint.update(str(path.relative_to(filelock)).encode() + b"\0")
        fingerprint.update(path.read_bytes())
    assert fingerprint.hexdigest() == cache_profile["filelock_python_sources_sha256"]
    source = Path(prior["retained_cache_entry"])
    assert source.stat().st_size == manifest["bytes"] and sha256(source) == manifest["sha256"]
    assert subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip() == prior["commit"]
    assert not subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain"], text=True)
    (extension,) = (checkout / "veros/core/special").glob("tdma_cuda_*.so")
    assert sha256(extension) == original["gpu_extension_sha256"]
    assert all(sha256(assets / name) == digest for name, digest in original["inputs"].items())
    assert psutil.virtual_memory().available / 2**20 >= budget["process_memory_mib"] + budget["reserve_mib"]
    free = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True))
    assert free >= budget["minimum_free_gpu_mib"]
    for pid in subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).split():
        try:
            args = psutil.Process(int(pid)).cmdline()
        except psutil.NoSuchProcess:
            continue
        assert all("veros" not in arg and "optimization-continuation" not in arg for arg in args), pid
    output = ROOT / PREFIX / "result.json"
    destination = ROOT / f"{PREFIX}-guard.json"
    assert not destination.exists()
    output.parent.mkdir()
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    os.chdir(checkout)
    with tempfile.TemporaryDirectory(prefix="veros-tracer-seed-cache-") as temporary:
        entry = Path(temporary) / source.name
        shutil.copyfile(source, entry)
        assert sha256(entry) == manifest["sha256"]
        os.environ.update(
            VEROS_ASSET_DIR=str(assets), VEROS_USE_SPECIAL_TDMA="1", JAX_PLATFORMS="cuda,cpu",
            JAX_ENABLE_COMPILATION_CACHE="true", JAX_COMPILATION_CACHE_DIR=temporary,
            JAX_COMPILATION_CACHE_MAX_SIZE="268435456", JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="5",
            JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES="none", JAX_RAISE_PERSISTENT_CACHE_ERRORS="true",
            XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1",
            XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=str(budget["jax_gpu_memory_fraction"]),
            OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2", MALLOC_TRIM_THRESHOLD_="65536",
            PYTHONPATH=os.pathsep.join((str(checkout), str(filelock.parent))),
        )
        command = [sys.executable, str(Path(__file__)), "--worker", str(output)]
        report = guarded(command, destination, timeout=budget["timeout_seconds"],
                         memory_mib=budget["process_memory_mib"], reserve_mib=budget["reserve_mib"])
    report.update(command=command, public_head=prior["commit"], admission_free_gpu_mib=free,
                  gpu_extension_sha256=sha256(extension), retained_entry_sha256=sha256(source))
    write(destination, report)
    print(report, flush=True)


if __name__ == "__main__":
    specification = read(f"{PREFIX}-specification.json")
    assert sha256(Path(__file__)) == specification["producer_sha256"]
    if sys.argv[1] == "--worker":
        worker(specification, Path(sys.argv[2]))
    else:
        launch(specification, *(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
