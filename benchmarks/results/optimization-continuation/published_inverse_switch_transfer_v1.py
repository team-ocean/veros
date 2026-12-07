"""Test a pressure-confirmed TKE branch jump in the original inverse observations."""

import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from published_anchor_pressure_crossing_v1 import input_evidence
from published_anchor_pressure_oracle_v1 import anchored
from published_directional_ordinary_v1 import read, write
from published_geometry_anchor_v1 import PAYLOAD, ROOT, sha256
from published_inverse_ordinary_v1 import training_observations


PREFIX = "published-inverse-switch-transfer-v1"


def reference(spec):
    crossing = read(spec["crossing"], spec["crossing_sha256"])
    assert crossing["all_holdouts_pass"]
    crossing_spec_name = "published-anchor-pressure-crossing-v1-specification.json"
    crossing_spec = read(crossing_spec_name, crossing["sources"][crossing_spec_name])
    window, win_spec, single = input_evidence(crossing_spec)
    partition = read(spec["loss_partition"], spec["loss_partition_sha256"])
    target = partition["contributions"][0]
    assert (target["day"], target["group"], target["level_bottom_up"]) == (20, "north_temperature", spec["temperature_level"])
    lanes = {"baseline": (None, 0.0)}
    for ray in single["rays"]:
        label = ray["field"]
        lanes[f"{label}_slope"] = (label, single["scales"][1])
        for side, alpha in crossing_spec["holdouts"][label].items():
            lanes[f"{label}_{side}"] = (label, alpha)
    lanes["jump_training"] = ("du", -single["scales"][0])
    assert list(lanes) == spec["lanes"]
    return crossing, window, win_spec, single, lanes


def worker(spec, output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmarks.ad_demos.common import CP
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros.checkpointing import CheckpointedIntegrator
    from veros.core.special import tdma_, tdma_cuda_

    started = time.monotonic()
    crossing, window, window_spec, single, lanes = reference(spec)
    capture, (regular, source, archived, path) = anchored(single)
    runtime = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert runtime == source["runtime"] and jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    assert sha256(Path(tdma_cuda_.__file__)) == source["gpu_extension_sha256"]
    report = dict(status="running", phase="setup", new_ocean_steps=0, runtime=runtime, lanes={})
    write(output, report)
    ocean = ResearchOcean(dict(archived["config"], artifact_directory=str(output.parent)), CASES[regular["case"]])
    prepared = ocean.prepared
    settings = prepared._template.settings
    assert settings.enable_tke and settings.enable_kappaH_profile and not settings.enable_tke_positive_diffusion
    assert list(ocean.initial.variables.fields()) == capture["variable_names"]
    _, structure = jax.tree.flatten(ocean.initial)
    with np.load(PAYLOAD, allow_pickle=False) as archive:
        arrays = [archive[f"leaf_{i}"] for i in range(len(capture["schema"]))]
        assert [[list(value.shape), value.dtype.str] for value in arrays] == capture["schema"]
        state = jax.tree.unflatten(structure, [jax.device_put(value) for value in arrays])
    del arrays
    parameters = prepared.validate_parameters({key: jnp.asarray(value, dtype=jnp.float64) for key, value in capture["parameters"].items()})
    expected = {frame["day"]: frame for frame in path["boundaries"]}

    def field_hashes(carry):
        return {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest() for name, value in carry.variables.items()}

    assert field_hashes(state) == expected[10]["field_digests"] and int(state.variables.itt) == 10
    history = int(state.variables.taum1)
    driver = CheckpointedIntegrator(prepared, terminal_objective=lambda carry: jnp.asarray(0.0))
    payloads = ("published-anchor-pressure-window-v1/ordinary.npz", "published-anchor-pressure-crossing-v1/holdout-pressures.npz")
    for name, digest in zip(payloads, (window["sources"][payloads[0]], crossing["sources"][payloads[1]]), strict=True):
        assert sha256(ROOT / name) == digest
    parent_labels = dict(baseline="baseline", du_slope="du_1_plus", dv_slope="dv_1_plus", jump_training="du_0_minus")
    pressure_controls = {}
    focal_controls = {}
    with np.load(ROOT / payloads[0], allow_pickle=False) as prev, np.load(ROOT / payloads[1], allow_pickle=False) as holdouts:
        for key in lanes:
            if key in parent_labels:
                pressure_controls[key] = prev[f"{parent_labels[key]}_pressure"]
                focal_controls[key] = np.asarray(window["focal_by_day"][parent_labels[key]])
            else:
                pressure_controls[key] = holdouts[key]
    raw_crossing_name = "published-anchor-pressure-crossing-v1/native.json"
    raw_crossing = read(raw_crossing_name, crossing["sources"][raw_crossing_name])
    for key in raw_crossing["lanes"]:
        focal_controls[key] = np.asarray([[row["focal_tke"], row["focal_kappaH"]] for row in raw_crossing["lanes"][key]["daily"]])

    def observe(carry):
        return training_observations(ocean, carry, CP)

    original_day10 = np.asarray(expected[10]["reference_observations"], dtype=np.longdouble)
    np.testing.assert_array_equal(observe(state), original_day10)
    section = ocean.section
    observed_slots = np.array([*range(2 * ocean.nz), ocean.heat_transport_index, ocean.amoc_index])
    data = dict(north=np.asarray(ocean.north), atlantic=np.asarray(ocean.atlantic), section=section,
                cp=CP, reference_density=settings.rho_0, scales=np.asarray(ocean.observation_scales)[observed_slots],
                initial_observations=original_day10)
    geometry = {name: np.asarray(state.variables.get(name)) for name in
                ("area_t", "hfacT", "hfacV", "maskV", "dzt", "dxt", "zt", "cosu", "kbot", "maskT", "maskW")}
    data.update(geometry)
    current = {}
    rays = {item["field"]: item for item in single["rays"]}
    for key, (label, alpha) in lanes.items():
        if label is None:
            current[key] = state
            continue
        x, y = rays[label]["face"]
        wet = state.variables.get({"du": "maskU", "dv": "maskV"}[label])[x, y]
        fields = state.variables.get(label).at[x, y, :, history].add(alpha * rays[label]["amplitude"] * wet)
        current[key] = prepared.replace_variables(state, **{label: fields})
    focus = tuple(window_spec["focal_index"])
    report["anchor_fields"] = len(expected[10]["field_digests"])

    def sweep(first, last):
        for key, carry in current.items():
            rows = report["lanes"].setdefault(key, {})
            for day in range(first, last + 1):
                assert report["new_ocean_steps"] < spec["budget"]["maximum_native_steps"]
                if last == 20:
                    before = float(carry.variables.tke[focus + (int(carry.variables.tau),)])
                carry = driver._forward(carry, parameters, {})[0]
                prepared.check_status(carry)
                assert int(carry.variables.itt) == day
                report["new_ocean_steps"] += 1
                if last == 20:
                    np.testing.assert_array_equal([before, float(carry.variables.kappaH[focus])], focal_controls[key][day-11])
            if key == "baseline":
                assert field_hashes(carry) == expected[last]["field_digests"]
                np.testing.assert_array_equal(observe(carry), np.asarray(expected[last]["reference_observations"], dtype=np.longdouble))
            for name in ("hfacT", "hfacV", "kbot", "maskT", "maskW"):
                np.testing.assert_array_equal(np.asarray(carry.variables.get(name)), geometry[name])
            vs = carry.variables
            tau = int(vs.tau)
            if last == 20:
                np.testing.assert_array_equal(np.asarray(vs.psi[2:-2, 2:-2, tau]), pressure_controls[key])
            for field in ("temp", "salt"):
                data[f"{key}_{last}_{field}"] = np.asarray(vs.get(field)[2:-2, 2:-2, :, tau])
            data[f"{key}_{last}_v"] = np.asarray(vs.v[2:-2, section, :, tau])
            data[f"{key}_{last}_b1"] = np.asarray(vs.B1_gm[2:-2, section])
            obs = observe(carry)
            assert np.isfinite(obs).all()
            rows[str(last)] = [str(x) for x in obs]
            current[key] = carry
            write(output, report)

    report["phase"] = "day20"
    sweep(11, 20)
    level = spec["temperature_level"]
    scalar = {key: np.longdouble(row["20"][level]) for key, row in report["lanes"].items()}
    base = scalar["baseline"]
    slopes = {name: (scalar[f"{name}_slope"] - base) / lanes[f"{name}_slope"][1] for name in rays}
    jump = scalar["jump_training"] - base - lanes["jump_training"][1] * slopes["du"]
    predictions = {}
    for key, (label, alpha) in lanes.items():
        if "recipient" in key:
            predicted = alpha * slopes[label] + (jump if key.endswith("_off") else 0)
            predictions[key] = float(predicted - (scalar[key] - base))
    enough_signal = abs(jump) * float(data["scales"][level]) >= spec["minimum_day20_signal_k"]
    pass20 = bool(enough_signal and max(abs(value) for value in predictions.values()) <= spec["relative_jump_tolerance"] * abs(jump))
    report["day20_screen"] = dict(passes=pass20, normalized_jump=float(jump), prediction_errors=predictions)
    write(output, report)
    if pass20:
        report["phase"] = "day30"
        sweep(21, 30)
    filepath = output.with_name("observations.npz")
    with filepath.open("xb") as stream:
        np.savez_compressed(stream, **data)
    assert filepath.stat().st_size <= spec["budget"]["maximum_payload_bytes"]
    report.update(status="completed_inverse_switch_transfer", phase="complete", day30_evaluated=pass20,
                  payload_sha256=sha256(filepath), specification_sha256=sha256(ROOT / f"{PREFIX}-specification.json"),
                  producer_sha256=sha256(Path(__file__)), seconds=time.monotonic()-started)
    write(output, report)


def launch(spec, checkout, assets):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    _, _, _, single, _ = reference(spec)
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
