"""Compare a cached CUDA pressure cotangent to sparse and ordinary references."""

import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

from published_anchor_pressure_oracle_v1 import PREFIX, anchored
from published_directional_ordinary_v1 import read, write
from published_geometry_anchor_v1 import PAYLOAD, ROOT, sha256
from published_reverse_tracer_seeds_v2 import evidence


def bound_inputs(spec):
    cache_spec = read(spec["cache_input_spec"], spec["cache_input_spec_sha256"])
    prior, warm, manifest, original = evidence(cache_spec)
    tracer = read(spec["tracer_reference"], spec["tracer_reference_sha256"])
    assert tracer["all_comparisons_pass"] and tracer["reverse_cache_hits"][0]["key"] == manifest["cache_key"]
    native_spec = read(f"{PREFIX}/native-specification.json")
    for name, digest in native_spec["sources"].items():
        assert sha256(ROOT / name) == digest, name
    oracle = read(f"{PREFIX}/oracle.json")
    assert oracle["status"] == "verified_sparse_surface_pressure_oracle"
    assert oracle["payload_sha256"] == native_spec["sources"][f"{PREFIX}/oracle.npz"]
    assert oracle["specification_sha256"] == native_spec["sources"][f"{PREFIX}-specification.json"]
    assert not read(f"{PREFIX}-oracle-guard.json").get("returncode")
    assert native_spec["producer_sha256"] == sha256(Path(__file__))
    return cache_spec, prior, warm, manifest, original, oracle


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
    _, prior, warm, manifest, original, oracle = bound_inputs(spec)
    capture, (regular, source, archived, path) = anchored(spec)
    runtime = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert original["runtime"] == source["runtime"] == runtime and jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    assert original["gpu_extension_sha256"] == source["gpu_extension_sha256"] == sha256(Path(tdma_cuda_.__file__))
    entry = Path(os.environ["JAX_COMPILATION_CACHE_DIR"]) / (manifest["cache_key"] + "-cache")
    assert entry.stat().st_size == manifest["bytes"] and sha256(entry) == manifest["sha256"]
    report = dict(status="running", phase="setup", runtime=runtime, new_forward_steps=0, new_reverse_calls=0,
                  cache_hits=[], denied_cold_reverse_compiles=0, differences={})
    write(output, report)
    config = dict(warm["config"], artifact_directory=str(output.parent), xla_flags=os.environ["XLA_FLAGS"])
    assert all(config[name] == archived["config"][name] for name in ("setup", "mode", "physics", "neutral_policy", "spinup_steps"))
    ocean = ResearchOcean(config, CASES[regular["case"]])
    prepared = ocean.prepared
    settings = prepared._template.settings
    assert settings.enable_partial_cells and settings.enable_cyclic_x and not settings.enable_streamfunction
    for srckey, target in (("grav", "gravity"), ("dt_mom", "dt_mom"), ("dt_tracer", "dt_tracer"), ("AB_eps", "adams_bashforth_epsilon")):
        assert getattr(settings, srckey) == spec[target]
    leaves, structure = jax.tree.flatten(ocean.initial)
    assert list(ocean.initial.variables.fields()) == capture["variable_names"]

    def schema(values):
        return [[list(value.shape), np.dtype(value.dtype).str] for value in values]

    assert schema(leaves) == capture["schema"]
    with np.load(PAYLOAD, allow_pickle=False) as archive:
        keys = [f"leaf_{i}" for i in range(len(leaves))]
        assert archive.files == keys
        data = [archive[name] for name in keys]
        assert schema(data) == capture["schema"]
        initial = jax.tree.unflatten(structure, [jax.device_put(value) for value in data])
    del data
    parameters = prepared.validate_parameters({key: jnp.asarray(value, dtype=jnp.float64) for key, value in capture["parameters"].items()})

    def field_hashes(carry):
        return {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest() for name, value in carry.variables.items()}

    shas = field_hashes(initial)
    expected = next(frame["field_digests"] for frame in path["boundaries"] if frame["day"] == spec["anchor_day"])
    assert shas == expected and len(shas) == 137 and int(initial.variables.itt) == spec["anchor_day"]
    prepared.check_status(initial)
    report["anchor_matches"] = len(shas)
    history_slot, final_slot = int(initial.variables.taum1), int(initial.variables.taup1)
    assert history_slot not in (int(initial.variables.tau), final_slot)
    report.update(history_slot=history_slot, final_slot=final_slot, phase="ordinary")
    write(output, report)

    driver = CheckpointedIntegrator(prepared, terminal_objective=lambda carry: jnp.asarray(0.0))
    driver._memory_analysis = lambda *args: None
    geometry = ("kbot", "maskT", "maskU", "maskV", "maskW", "maskZ", "hfacT", "hfacU", "hfacV", "ht", "hu", "hv", "dzt", "dzw")

    def pressure(carry):
        prepared.check_status(carry)
        assert int(carry.variables.itt) == spec["anchor_day"] + 1 and int(carry.variables.tau) == final_slot
        for name in geometry:
            np.testing.assert_array_equal(np.asarray(carry.variables.get(name)), np.asarray(initial.variables.get(name)))
        return np.asarray(carry.variables.psi[2:-2, 2:-2, final_slot])

    def ordinary(carry):
        assert report["new_forward_steps"] < spec["budget"]["maximum_forward_steps"]
        stepped = driver._forward(carry, parameters, {})[0]
        report["new_forward_steps"] += 1
        return stepped, pressure(stepped)

    baseline, base_pressure = ordinary(initial)
    ordinary_hashes = field_hashes(baseline)
    assert len(ordinary_hashes) == 137 and driver._forward._cache_size() == 1
    saved = dict(baseline=base_pressure)
    report["ordinary_field_hashes"] = ordinary_hashes
    del baseline
    for ray in spec["rays"]:
        name, (x, y), amplitude = ray["field"], ray["face"], ray["amplitude"]
        wet = initial.variables.get({"du": "maskU", "dv": "maskV"}[name])[x, y]
        assert int(wet.sum()) == oracle["rows"][name]["wet_levels"]
        values = initial.variables.get(name)
        report["differences"][name] = []
        for i, epsilon in enumerate(spec["scales"]):
            samples = []
            for label, sign in (("plus", 1), ("minus", -1)):
                changed = values.at[x, y, :, history_slot].add(sign * epsilon * amplitude * wet)
                perturbed = prepared.replace_variables(initial, **{name: changed})
                _, final = ordinary(perturbed)
                saved[f"{name}_{i}_{label}"] = final
                samples.append(sum(w * float(final[ix - 2, iy - 2]) for ix, iy, w in spec["pressure_weights"]))
            report["differences"][name].append(dict(epsilon=epsilon, observations=samples, centered=(samples[0] - samples[1]) / (2 * epsilon)))
            write(output, report)
    path = output.with_name("native-pressures.npz")
    with path.open("xb") as stream:
        np.savez_compressed(stream, **saved)
    report.update(pressure_payload_sha256=sha256(path), phase="reverse")
    write(output, report)
    read_cache = compiler._cache_read
    compile_and_load = compiler.backend_compile_and_load

    def cache_read(symbol, key, *args):
        if symbol != "jit_reverse":
            return read_cache(symbol, key, *args)
        assert manifest["cache_key"] == key and not report["cache_hits"]
        begin = time.monotonic()
        executable, prior_time = read_cache(symbol, key, *args)
        assert executable is not None, "Missing frozen reverse executable"
        report["cache_hits"].append(dict(key=key, load_seconds=time.monotonic() - begin, cached_compile_seconds=prior_time))
        write(output, report)
        return executable, prior_time

    def compile_without_reverse(backend, computation, *args, **kwargs):
        if str(computation.operation.attributes["sym_name"]) == '"jit_reverse"':
            report["denied_cold_reverse_compiles"] += 1
            write(output, report)
            raise RuntimeError("Unexpected reverse compilation after cache admission")
        return compile_and_load(backend, computation, *args, **kwargs)

    compiler._cache_read = cache_read
    compiler.backend_compile_and_load = compile_without_reverse
    zero = jax.tree.map(lambda value: jnp.zeros_like(value) if np.issubdtype(value.dtype, np.floating)
                        else np.zeros(value.shape, dtype=jax.dtypes.float0), initial)
    weight = zero.variables.psi
    for x, y, value in spec["pressure_weights"]:
        weight = weight.at[x, y, final_slot].set(value)
    seed = prepared.replace_variables(zero, psi=weight)
    result = driver.value_and_grad(initial, n_steps=1, schedule=BinomialSchedule(1, ram_checkpoints=1),
                                   parameters=parameters, terminal_cotangent=seed)
    assert len(report["cache_hits"]) == 1 and not report["denied_cold_reverse_compiles"]
    report["new_reverse_calls"] = result.statistics["reverse_steps"]
    report["new_forward_steps"] += result.statistics["forward_steps"] + result.statistics["recomputed_steps"]
    assert report["new_reverse_calls"] == spec["budget"]["maximum_reverse_calls"]
    assert report["new_forward_steps"] <= spec["budget"]["maximum_forward_steps"]
    pressure(result.final)
    assert field_hashes(result.final) == ordinary_hashes
    for ray in spec["rays"]:
        name = ray["field"]
        x, y = ray["face"]
        gradient = np.asarray(result.gradient.variables.get(name)[x, y, :, history_slot])
        assert np.isfinite(gradient).all()
        report["differences"][f"{name}_adjoint"] = gradient.tolist()
    assert sha256(entry) == manifest["sha256"]
    report.update(status="completed_cached_surface_pressure_comparison", phase="complete", replay_fields=137,
                  retained_cache_sha256=manifest["sha256"], producer_sha256=sha256(Path(__file__)), seconds=time.monotonic()-started)
    write(output, report)


def launch(spec, checkout, assets):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    old, prior, _, manifest, original, _ = bound_inputs(spec)
    budget = spec["budget"]
    cache_profile = read(old["cache_profile"], old["cache_profile_sha256"])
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
    output = ROOT / PREFIX / "native.json"
    destination = ROOT / f"{PREFIX}-native-guard.json"
    assert not output.exists() and not destination.exists()
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    os.chdir(checkout)
    with tempfile.TemporaryDirectory(prefix="veros-anchor-pressure-cache-") as temporary:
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
        report = guarded(command, destination, timeout=budget["gpu_timeout_seconds"],
                         memory_mib=budget["process_memory_mib"], reserve_mib=budget["reserve_mib"])
    report.update(command=command, public_head=prior["commit"], admission_free_gpu_mib=free,
                  gpu_extension_sha256=sha256(extension), retained_entry_sha256=sha256(source))
    write(destination, report)
    print(report, flush=True)


if __name__ == "__main__":
    specification = read(f"{PREFIX}-specification.json")
    if sys.argv[1] == "--worker":
        worker(specification, Path(sys.argv[2]))
    else:
        launch(specification, *(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
