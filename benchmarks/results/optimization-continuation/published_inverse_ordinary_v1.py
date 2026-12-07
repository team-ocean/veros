"""Reconstruct the original three-window inverse loss on the published CUDA build."""

import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from published_directional_ordinary_v1 import read, write
from published_directional_v1 import ROOT, TOPOLOGY, sha256


PREFIX = "published-inverse-ordinary-v1"


def fixed_inputs(spec):
    source = read(spec["published_source"], spec["published_source_sha256"])
    historical = read(spec["historical_ordinary"], spec["historical_ordinary_sha256"])
    products = read(spec["historical_products"], spec["historical_products_sha256"])
    audit = historical["metrics"]["gradient_audits"][0]
    assert historical["status"] == "passed" and products["complete_objective_transpose_matches"]
    assert audit["direction"] == products["direction"] and audit["point"] == [0] * 4
    expected = {row["epsilon"]: row["central_difference"] for row in audit["samples"]}
    assert all(abs(expected[radius] - audit["derivative"]) <=
               spec["ordinary_atol"] + spec["ordinary_rtol"] * abs(audit["derivative"]) for radius in spec["radii"])
    assert [row["end"] for row in products["windows"]][::-1] == spec["boundaries"]
    return source, products["config"], audit


def training_observations(ocean, carry, cp):
    import numpy as np

    fields = carry.variables
    ny = np.asarray(fields.yt).size
    tau = int(fields.tau)
    dtype = np.longdouble
    temp = np.asarray(fields.temp[..., tau], dtype=dtype)
    salt = np.asarray(fields.salt[..., tau], dtype=dtype)
    thickness = np.asarray(fields.dzt, dtype=dtype)
    north = np.asarray(ocean.north)
    layer_volume = (np.asarray(fields.area_t[2:-2, 2:-2], dtype=dtype)[..., None] * thickness *
                    np.asarray(fields.hfacT[2:-2, 2:-2], dtype=dtype) * north[..., None])
    denominator = np.maximum(1, layer_volume.sum(axis=(0, 1)))
    profiles = [np.sum(tracer[2:-2, 2:-2] * layer_volume, axis=(0, 1)) / denominator for tracer in (temp, salt)]
    section = ocean.section
    assert 2 <= section < ny - 2
    column_width = np.asarray(fields.dxt[2:-2], dtype=dtype)[:, None] * dtype(fields.cosu[section])
    section_fraction = np.asarray(fields.hfacV[2:-2, section], dtype=dtype)
    aperture = thickness * section_fraction
    transport = column_width * aperture * np.asarray(fields.v[2:-2, section, :, tau], dtype=dtype)
    if ocean.sim.state.settings.enable_skew_diffusion:
        streamfunction = np.asarray(fields.B1_gm[2:-2, section], dtype=dtype)
        increments = np.diff(streamfunction, axis=-1, prepend=0)
        transport += increments * column_width * np.asarray(fields.maskV[2:-2, section])
    transport *= np.asarray(ocean.atlantic)[:, None]
    heat = dtype(cp) * dtype(ocean.sim.state.settings.rho_0) * np.sum(
        transport * (temp[2:-2, section] + temp[2:-2, section + 1]) / 2)
    upper_edge = np.asarray(fields.zt, dtype=dtype) + thickness / 2
    upper = np.minimum(np.maximum(0, upper_edge + 1000), aperture) / np.maximum(aperture, dtype("1e-20"))
    amoc = -np.sum(transport * (1 - upper))
    scale = np.asarray(ocean.observation_scales, dtype=dtype)
    indices = [*range(2 * ocean.nz), ocean.heat_transport_index, ocean.amoc_index]
    return np.concatenate((*profiles, [heat, amoc])) / scale[indices]


def allowable_interval(observation, rtol, atol):
    lower, upper = observation - atol, observation + atol
    return lower / (1 + rtol if lower >= 0 else 1 - rtol), upper / (1 - rtol if upper >= 0 else 1 + rtol)


def worker(spec, output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import hashlib
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmarks.ad_demos.common import CP
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from benchmarks.ad_demos.responses import Response
    from veros.core.special import tdma_

    source, historical, audit = fixed_inputs(spec)
    versions = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert versions == source["runtime"]
    assert jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    config = {name: historical[name] for name in ("setup", "mode", "physics", "neutral_policy", "spinup_steps", "steps")}
    assert config["neutral_policy"] == "nonstable"
    config.update(device="gpu", artifact_directory=str(output.parent), ram_checkpoints=1, disk_checkpoints=0)
    report = dict(status="running", config=config, native_steps=0, paths={}, runtime=versions)
    started = time.monotonic()

    def save(phase, **data):
        report.update(data, phase=phase, seconds=time.monotonic() - started)
        write(output, report)

    save("setup")
    ocean = ResearchOcean(config, CASES[spec["case"]])
    response = Response(ocean, spec["control_indices"], config)
    prepared = ocean.prepared
    assert response.finite_provider().specifications() == [(0, 0, tuple(spec["boundaries"]))]
    assert ocean.dt == 86400
    assert prepared._template.settings.enable_neutral_nonstable_zero_slope
    observe = jax.jit(ocean.observe)
    indices = jnp.asarray([*range(2 * ocean.nz), ocean.heat_transport_index, ocean.amoc_index])
    point = jnp.asarray(audit["point"], dtype=jnp.float64)
    direction = jnp.asarray(audit["direction"], dtype=jnp.float64)
    truth = jnp.linspace(0.15, 0.4, point.size)
    observation_tolerance = dict(rtol=spec["observation_oracle_rtol"], atol=spec["observation_oracle_atol"])

    def digests(carry, fields):
        return {name: hashlib.sha256(np.ascontiguousarray(carry.variables.get(name))).hexdigest() for name in fields}

    def trajectory(label, controls, *, compare_topology):
        row = dict(controls=np.asarray(controls).tolist(), boundaries=[])
        report["paths"][label] = row
        save(label)
        carry, parameters = ocean.controls(response.full(controls), phase_days=0)
        prepared.check_status(carry)
        row["initial_topology"] = digests(carry, TOPOLOGY)
        if compare_topology:
            assert row["initial_topology"] == report["paths"]["base"]["initial_topology"]
        previous = 0
        for boundary in spec["boundaries"]:
            report["native_steps"] += boundary - previous
            assert report["native_steps"] <= spec["budget"]["native_steps"]
            carry, _ = prepared.advance(carry, n_steps=boundary - previous, parameters=parameters, final_only=True)
            prepared.check_status(carry)
            frame = digests(carry, carry.variables.fields())
            if compare_topology:
                baseline = report["paths"]["base"]["boundaries"][len(row["boundaries"])]["field_digests"]
                assert all(frame[name] == baseline[name] for name in TOPOLOGY)
            actual = np.asarray(observe(carry)[indices])
            reference = training_observations(ocean, carry, CP)
            np.testing.assert_allclose(actual, reference, **observation_tolerance)
            row["boundaries"].append(dict(day=boundary, public_observations=actual.tolist(), field_digests=frame,
                                          reference_observations=[str(value) for value in reference],
                                          maximum_oracle_discrepancy=float(np.max(abs(actual-reference)))))
            previous = boundary
            save(label)

    trajectory("base", point, compare_topology=False)
    trajectory("truth", truth, compare_topology=False)
    for radius in spec["radii"]:
        for sign in (-1, 1):
            trajectory(format(sign * radius, ".0e"), point + sign * radius * direction, compare_topology=True)

    paths = report["paths"]
    for lane, dtype, field in (("public", np.float64, "public_observations"),
                                ("oracle", np.longdouble, "reference_observations")):
        values = {label: np.asarray([frame[field] for frame in row["boundaries"]], dtype=dtype)
                  for label, row in paths.items()}
        goal = values["truth"]
        scale = np.maximum(abs(goal - values["base"]), dtype("0.001"))
        for label, payload in paths.items():
            residual = (values[label] - goal) / scale
            payload[lane + "_loss"] = str(np.mean(residual**2, dtype=dtype))
    comparison = []
    for radius in spec["radii"]:
        plus, minus = paths[format(radius, ".0e")], paths[format(-radius, ".0e")]
        difference = lambda lane: (np.longdouble(plus[lane + "_loss"]) - np.longdouble(minus[lane + "_loss"])) / (2 * np.longdouble(radius))
        public, oracle = difference("public"), difference("oracle")
        # Bound differencing error using the observed independent differences in loss.
        envelope = sum(abs(np.longdouble(row["public_loss"]) - np.longdouble(row["oracle_loss"])) for row in (plus, minus))
        envelope /= 2 * np.longdouble(radius)
        assert abs(public - oracle) <= envelope + np.longdouble("1e-12")
        assert envelope < (spec["ordinary_atol"] + spec["ordinary_rtol"] * abs(oracle)) / 20
        interval = allowable_interval(float(public), spec["ordinary_rtol"], spec["ordinary_atol"])
        comparison.append(dict(radius=radius, public_difference=float(public), oracle_difference=float(oracle),
                               loss_evaluation_error_bound=float(envelope), allowable_derivative=interval))
    intersection = max(row["allowable_derivative"][0] for row in comparison), min(row["allowable_derivative"][1] for row in comparison)
    save("complete", status="ordinary_compared", comparisons=comparison, common_derivative_interval=intersection,
         common_derivative_possible=intersection[0] <= intersection[1], gpu_allocator=jax.devices("gpu")[0].memory_stats())


def launch(spec, checkout, assets):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    source, _, _ = fixed_inputs(spec)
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
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    specification_path = ROOT / f"{PREFIX}-specification.json"
    specification = json.loads(specification_path.read_text())
    assert sha256(Path(__file__)) == specification["producer_sha256"]
    if sys.argv[1] == "--worker":
        worker(specification, Path(sys.argv[2]))
    else:
        launch(specification, *(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
