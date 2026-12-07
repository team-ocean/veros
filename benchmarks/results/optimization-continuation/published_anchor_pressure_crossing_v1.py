"""Probe a predicted TKE recipient crossing around the saved day-17 margin."""

import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from published_anchor_pressure_oracle_v1 import anchored
from published_directional_ordinary_v1 import read, write
from published_geometry_anchor_v1 import PAYLOAD, ROOT, sha256


PREFIX = "published-anchor-pressure-crossing-v1"


def input_evidence(spec):
    window = read(spec["window"], spec["window_sha256"])
    window_spec = read("published-anchor-pressure-window-v1-specification.json", window["sources"]["published-anchor-pressure-window-v1-specification.json"])
    single = read(window_spec["one_step_spec"], window_spec["one_step_spec_sha256"])
    assert window["status"] == "independently_verified_pressure_window" and not window["numerical_gate_passes"]
    return window, window_spec, single


def worker(spec, output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros.checkpointing import CheckpointedIntegrator
    from veros.core.special import tdma_, tdma_cuda_

    started = time.monotonic()
    window, win_spec, single = input_evidence(spec)
    capture, (regular, source, archived, path) = anchored(single)
    runtime = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert runtime == source["runtime"] and jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    assert sha256(Path(tdma_cuda_.__file__)) == source["gpu_extension_sha256"]
    report = dict(status="running", new_ocean_steps=0, runtime=runtime, lanes={})
    write(output, report)
    ocean = ResearchOcean(dict(archived["config"], artifact_directory=str(output.parent)), CASES[regular["case"]])
    prepared = ocean.prepared
    settings = prepared._template.settings
    assert settings.enable_tke and settings.enable_kappaH_profile and not settings.enable_tke_positive_diffusion
    structure = jax.tree.structure(ocean.initial)
    assert list(ocean.initial.variables.fields()) == capture["variable_names"]
    with np.load(PAYLOAD, allow_pickle=False) as archive:
        values = [archive[f"leaf_{i}"] for i in range(len(capture["schema"]))]
        assert [[list(value.shape), value.dtype.str] for value in values] == capture["schema"]
        initial = jax.tree.unflatten(structure, [jax.device_put(value) for value in values])
    del values
    expected = next(frame["field_digests"] for frame in path["boundaries"] if frame["day"] == single["anchor_day"])
    hashes = {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest() for name, value in initial.variables.items()}
    assert hashes == expected and len(hashes) == 137 and int(initial.variables.itt) == single["anchor_day"]
    parameters = prepared.validate_parameters({key: jnp.asarray(value, dtype=jnp.float64) for key, value in capture["parameters"].items()})
    driver = CheckpointedIntegrator(prepared, terminal_objective=lambda carry: jnp.asarray(0.0))
    frame_name = "published-anchor-pressure-window-v1/ordinary.npz"
    snapshot = ROOT / frame_name
    assert sha256(snapshot) == window["sources"][frame_name]
    with np.load(snapshot, allow_pickle=False) as archive:
        wet, recipients = archive["wet_w"], archive["recipients"]
        baseline_tke = archive["baseline_tke_margin"]
        baseline_diffusivity = archive["baseline_diffusivity_margin"]
        baseline_pressure = archive["baseline_pressure"]
    owned = (slice(2, -2), slice(2, -2))
    np.testing.assert_array_equal(wet, np.asarray(initial.variables.maskW[owned]))
    floor = np.maximum(settings.kappaH_min, (0.8 + 1.05 / settings.pi * np.arctan(
        (-np.asarray(initial.variables.zw) - 2500.0) / 222.2)) * 1e-4)
    c_k = float(parameters["c_k"])
    focus = tuple(win_spec["focal_index"])
    history = int(initial.variables.taum1)
    archived_outputs = {}
    for ray in single["rays"]:
        key, (x, y), amplitude = ray["field"], ray["face"], ray["amplitude"]
        momentum = initial.variables.get(key)
        active = initial.variables.get({"du": "maskU", "dv": "maskV"}[key])[x, y]
        for label, alpha in spec["holdouts"][key].items():
            trial = key + "_" + label
            changed = momentum.at[x, y, :, history].add(alpha * amplitude * active)
            state = prepared.replace_variables(initial, **{key: changed})
            rows = []
            for idx, day in enumerate(range(single["anchor_day"] + 1, win_spec["end_day"] + 1)):
                assert report["new_ocean_steps"] < spec["budget"]["native_steps"]
                before = np.asarray(state.variables.tke[..., int(state.variables.tau)])
                state = driver._forward(state, parameters, {})[0]
                report["new_ocean_steps"] += 1
                prepared.check_status(state)
                assert int(state.variables.itt) == day
                vs = state.variables
                for field in ("hfacT", "hfacU", "hfacV", "maskT", "maskW"):
                    np.testing.assert_array_equal(np.asarray(vs.get(field)), np.asarray(initial.variables.get(field)))
                field = np.minimum(settings.kappaM_max, c_k * np.asarray(vs.mxl[owned]) * np.asarray(vs.sqrttke[owned]))
                excess = field / np.asarray(vs.Prandtlnumber[owned]) - floor
                changed_recipients = np.count_nonzero((before[owned][recipients] > 0) != (baseline_tke[idx] > 0))
                changed_diffusivity = np.count_nonzero((excess[wet] > 0) != (baseline_diffusivity[idx] > 0))
                rows.append(dict(day=day, focal_tke=float(before[focus]), focal_kappaH=float(vs.kappaH[focus]),
                                 changed_recipients=int(changed_recipients), changed_diffusivity=int(changed_diffusivity)))
            pressure = np.asarray(state.variables.psi[2:-2, 2:-2, int(state.variables.tau)])
            assert pressure.shape == baseline_pressure.shape and np.isfinite(pressure).all()
            archived_outputs[trial] = pressure
            report["lanes"][trial] = dict(alpha=alpha, daily=rows)
            write(output, report)
    payload = output.with_name("holdout-pressures.npz")
    with payload.open("xb") as stream:
        np.savez_compressed(stream, **archived_outputs)
    report.update(status="completed_pressure_crossing_holdouts", anchor_fields=137,
                  payload_sha256=sha256(payload), specification_sha256=sha256(ROOT / f"{PREFIX}-specification.json"),
                  producer_sha256=sha256(Path(__file__)), seconds=time.monotonic() - started)
    write(output, report)


def launch(spec, checkout, assets):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    _, _, single = input_evidence(spec)
    _, (_, source, _, _) = anchored(single)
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
    output = ROOT / PREFIX / "native.json"
    destination = ROOT / f"{PREFIX}-guard.json"
    assert not output.exists() and not destination.exists()
    output.parent.mkdir()
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    os.chdir(checkout)
    os.environ.update(
        VEROS_ASSET_DIR=str(assets), VEROS_USE_SPECIAL_TDMA="1", JAX_PLATFORMS="cuda,cpu",
        JAX_ENABLE_COMPILATION_CACHE="false",
        XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.45",
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2", MALLOC_TRIM_THRESHOLD_="65536",
        PYTHONPATH=str(checkout),
    )
    command = [sys.executable, str(Path(__file__)), "--worker", str(output)]
    report = guarded(command, destination, timeout=budget["timeout_seconds"],
                     memory_mib=budget["process_memory_mib"], reserve_mib=budget["reserve_mib"])
    report.update(command=command, public_head=head, gpu_extension_sha256=sha256(extension), admission_free_gpu_mib=free)
    write(destination, report)
    print(report, flush=True)


if __name__ == "__main__":
    specification = read(f"{PREFIX}-specification.json")
    assert sha256(Path(__file__)) == specification["producer_sha256"]
    if sys.argv[1] == "--worker":
        worker(specification, Path(sys.argv[2]))
    else:
        launch(specification, *(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
