"""Measure ten-day pressure derivatives on the retained positive geometry carry."""

import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

from published_anchor_pressure_native_v1 import bound_inputs
from published_anchor_pressure_oracle_v1 import anchored
from published_directional_ordinary_v1 import read, write
from published_geometry_anchor_v1 import PAYLOAD, ROOT, sha256


PREFIX = "published-anchor-pressure-window-v1"


def reference(spec):
    single = read(spec["one_step_spec"], spec["one_step_spec_sha256"])
    pressure = read(spec["one_step_decision"], spec["one_step_decision_sha256"])
    event = read(spec["tke_event"], spec["tke_event_sha256"])
    assert pressure["all_comparisons_pass"] and pressure["replay_fields"] == 137
    assert pressure["sources"][spec["one_step_spec"]] == spec["one_step_spec_sha256"]
    assert event["status"] == "verified_local_tke_diffusivity_mechanism" and event["interface_level"] == spec["focal_index"][-1]
    return single, pressure, event


def worker(spec, output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    from jax._src import compiler
    import numpy as np
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros.checkpointing import BinomialSchedule, CheckpointedIntegrator, validate_schedule
    from veros.core.special import tdma_, tdma_cuda_

    started = time.monotonic()
    single, pressure_baseline, event = reference(spec)
    _, prior, warm, manifest, original, _ = bound_inputs(single)
    capture, (regular, source, archived, path) = anchored(single)
    runtime = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert original["runtime"] == source["runtime"] == runtime and jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    assert original["gpu_extension_sha256"] == source["gpu_extension_sha256"] == sha256(Path(tdma_cuda_.__file__))
    entry = Path(os.environ["JAX_COMPILATION_CACHE_DIR"]) / (manifest["cache_key"] + "-cache")
    assert entry.stat().st_size == manifest["bytes"] and sha256(entry) == manifest["sha256"]
    report = dict(status="running", phase="setup", runtime=runtime, new_forward_steps=0, new_reverse_calls=0,
                  cache_hits=[], denied_cold_reverse_compiles=0, lanes={})
    write(output, report)
    config = dict(warm["config"], artifact_directory=str(output.parent), xla_flags=os.environ["XLA_FLAGS"])
    assert all(config[name] == archived["config"][name] for name in ("setup", "mode", "physics", "neutral_policy", "spinup_steps"))
    ocean = ResearchOcean(config, CASES[regular["case"]])
    prepared = ocean.prepared
    settings = prepared._template.settings
    assert settings.enable_partial_cells and settings.enable_cyclic_x and not settings.enable_streamfunction
    assert settings.enable_tke and settings.enable_kappaH_profile and not settings.enable_tke_positive_diffusion
    for model_key, reference_key in (("grav", "gravity"), ("dt_mom", "dt_mom"), ("dt_tracer", "dt_tracer"), ("AB_eps", "adams_bashforth_epsilon")):
        assert getattr(settings, model_key) == single[reference_key]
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

    expected = {frame["day"]: frame["field_digests"] for frame in path["boundaries"]}
    anchor_day, end_day = single["anchor_day"], spec["end_day"]
    history_slot = int(initial.variables.taum1)
    assert field_hashes(initial) == expected[anchor_day] and int(initial.variables.itt) == anchor_day
    prepared.check_status(initial)
    report.update(anchor_matches=len(expected[anchor_day]), history_slot=history_slot, phase="ordinary")
    write(output, report)
    geometry = ("kbot", "maskT", "maskU", "maskV", "maskW", "maskZ", "hfacT", "hfacU", "hfacV", "ht", "hu", "hv", "dzt", "dzw")
    geometry_values = {name: np.asarray(initial.variables.get(name)) for name in geometry}
    owned = (slice(2, -2), slice(2, -2))
    w_support = geometry_values["maskW"][owned]
    recipients = w_support.copy()
    recipients[..., -1] = False
    focus = tuple(spec["focal_index"])
    assert geometry_values["maskW"][focus]
    floor = np.maximum(settings.kappaH_min, (0.8 + 1.05 / settings.pi * np.arctan(
        (-np.asarray(initial.variables.zw) - 2500.0) / 222.2)) * 1e-4)
    c_k = float(parameters["c_k"])
    driver = CheckpointedIntegrator(prepared, terminal_objective=lambda carry: jnp.asarray(0.0))
    driver._memory_analysis = lambda *args: None
    count = end_day - anchor_day
    schedule = BinomialSchedule(count, ram_checkpoints=spec["ram_checkpoints"])
    assert validate_schedule(schedule) == spec["schedule_counts"]

    def verify_geometry(carry):
        for name, value in geometry_values.items():
            np.testing.assert_array_equal(np.asarray(carry.variables.get(name)), value)

    def pressure(carry):
        return np.asarray(carry.variables.psi[2:-2, 2:-2, int(carry.variables.tau)])

    def observe(value):
        return float(sum(np.longdouble(weight) * value[x - 2, y - 2] for x, y, weight in single["pressure_weights"]))

    saved = dict(wet_w=w_support, recipients=recipients)

    def run(lane, start):
        state = start
        input_tke, activation, focals, observations = [], [], [], []
        for day in range(anchor_day + 1, end_day + 1):
            assert report["new_forward_steps"] < spec["budget"]["maximum_forward_steps"]
            input_values = np.asarray(state.variables.tke[..., int(state.variables.tau)])
            state = driver._forward(state, parameters, {})[0]
            report["new_forward_steps"] += 1
            prepared.check_status(state)
            assert int(state.variables.itt) == day
            verify_geometry(state)
            vs = state.variables
            raw = np.minimum(settings.kappaM_max, c_k * np.asarray(vs.mxl[owned]) * np.asarray(vs.sqrttke[owned]))
            raw = raw / np.asarray(vs.Prandtlnumber[owned])
            actual_kappa = np.asarray(vs.kappaH[owned])
            np.testing.assert_allclose(actual_kappa[w_support], np.maximum(raw, floor)[w_support], rtol=3e-14, atol=1e-18)
            input_tke.append(input_values[owned][recipients])
            activation.append((raw - floor)[w_support])
            focals.append((input_values[focus], float(vs.kappaH[focus])))
            observations.append(observe(pressure(state)))
            report["last_call"] = dict(lane=lane, day=day)
        saved[f"{lane}_tke_margin"] = np.stack(input_tke)
        saved[f"{lane}_diffusivity_margin"] = np.stack(activation)
        saved[f"{lane}_focal"] = np.asarray(focals)
        saved[f"{lane}_pressure"] = pressure(state)
        assert all(np.isfinite(saved[f"{lane}_{key}"]).all() for key in ("tke_margin", "diffusivity_margin", "focal", "pressure"))
        report["lanes"][lane] = dict(daily_observations=observations, terminal_observation=observations[-1])
        write(output, report)
        return state

    baseline = run("baseline", initial)
    assert field_hashes(baseline) == expected[end_day] and len(expected[end_day]) == 137
    expected_focal = event["daily_closure"][spec["published_path"]]
    for day, expected_fields in expected_focal.items():
        measured = saved["baseline_focal"][int(day) - anchor_day - 1]
        np.testing.assert_array_equal(measured, [expected_fields["tke"], expected_fields["kappaH"]])
    report["ordinary_field_hashes"] = expected[end_day]
    final_slot = int(baseline.variables.tau)
    report["final_slot"] = final_slot
    del baseline
    for ray in single["rays"]:
        name, (x, y), amplitude = ray["field"], ray["face"], ray["amplitude"]
        velocity = initial.variables.get(name)
        wet = initial.variables.get({"du": "maskU", "dv": "maskV"}[name])[x, y]
        assert int(wet.sum()) == pressure_baseline["rows"][name]["wet_levels"]
        for radius_index, epsilon in enumerate(single["scales"]):
            for label, sign in (("plus", 1), ("minus", -1)):
                changed = velocity.at[x, y, :, history_slot].add(sign * epsilon * amplitude * wet)
                run(f"{name}_{radius_index}_{label}", prepared.replace_variables(initial, **{name: changed}))
    payload = output.with_name("ordinary.npz")
    with payload.open("xb") as stream:
        np.savez_compressed(stream, **saved)
    assert payload.stat().st_size <= spec["budget"]["maximum_payload_bytes"]
    report.update(ordinary_payload_sha256=sha256(payload), ordinary_steps=report["new_forward_steps"], phase="reverse")
    write(output, report)
    del saved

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
    for x, y, value in single["pressure_weights"]:
        weight = weight.at[x, y, final_slot].set(value)
    seed = prepared.replace_variables(zero, psi=weight)
    result = driver.value_and_grad(initial, n_steps=count, schedule=schedule, parameters=parameters, terminal_cotangent=seed)
    assert len(report["cache_hits"]) == 1 and not report["denied_cold_reverse_compiles"]
    assert result.statistics["forward_signatures"] == 1
    stats = {key: result.statistics[key] for key in spec["schedule_counts"]}
    assert stats == spec["schedule_counts"]
    report["new_reverse_calls"] = stats["reverse_steps"]
    report["new_forward_steps"] += stats["forward_steps"] + stats["recomputed_steps"]
    assert report["new_forward_steps"] == spec["budget"]["maximum_forward_steps"]
    prepared.check_status(result.final)
    assert field_hashes(result.final) == expected[end_day] and sha256(entry) == manifest["sha256"]
    gradients = {}
    for ray in single["rays"]:
        name = ray["field"]
        x, y = ray["face"]
        gradient = np.asarray(result.gradient.variables.get(name)[x, y, :, history_slot])
        assert np.isfinite(gradient).all()
        gradients[name] = gradient.tolist()
    report.update(status="completed_cached_pressure_window", phase="complete", replay_fields=137,
                  gradients=gradients, schedule_counts=stats, peak_ram_checkpoint_bytes=result.statistics["peak_ram_bytes"],
                  retained_cache_sha256=manifest["sha256"], producer_sha256=sha256(Path(__file__)), seconds=time.monotonic()-started)
    write(output, report)


def launch(spec, checkout, assets):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    single, _, _ = reference(spec)
    old, prior, _, manifest, original, _ = bound_inputs(single)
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
    destination = ROOT / f"{PREFIX}-guard.json"
    assert not output.exists() and not destination.exists()
    output.parent.mkdir()
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    os.chdir(checkout)
    with tempfile.TemporaryDirectory(prefix="veros-pressure-window-cache-") as temporary:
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
