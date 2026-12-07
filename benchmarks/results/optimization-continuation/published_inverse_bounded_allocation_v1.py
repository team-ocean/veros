"""Replay the source states and evaluate the existing bounded allocation only."""

import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from published_directional_ordinary_v1 import read, write
from published_directional_v1 import ROOT, sha256
from published_inverse_ordinary_v1 import fixed_inputs
from published_inverse_tke_source_v1 import fixed_evidence as source_evidence


PREFIX = "published-inverse-bounded-allocation-v1"


def fixed_evidence(spec):
    prior = read(spec["primary"], spec["primary_sha256"])
    assert prior["status"] == "verified_conservative_frozen_recipient_switch"
    prefix = "published-inverse-tke-source-v1"
    parent_spec = f"{prefix}-specification.json"
    original = read(parent_spec, prior["sources"][parent_spec])
    regular, layer, archived, weights, daily, closure, captured = source_evidence(original)
    raw_name = f"{prefix}/result.json"
    native = read(raw_name, prior["sources"][raw_name])
    assert native["status"] == "verified_native_tke_capture"
    return regular, layer, archived, weights, daily, closure, captured, native, prior


def worker(spec, output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from benchmarks.ad_demos.responses import Response
    from veros.core.special import tdma_
    from veros.core.tke_energy import redistribute

    started = time.monotonic()
    regular, layer, archived, weights, daily, _, captured, native, _ = fixed_evidence(spec)
    source, _, _ = fixed_inputs(regular)
    runtime = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert runtime == source["runtime"] and jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    report = dict(status="running", new_ocean_steps=0, new_ocean_products=0, isolated_allocation_calls=0, paths={})
    write(output, report)
    ocean = ResearchOcean(dict(archived["config"], artifact_directory=str(output.parent)), CASES[regular["case"]])
    response = Response(ocean, regular["control_indices"], ocean.config)
    prepared = ocean.prepared
    settings = prepared._template.settings
    assert settings.enable_partial_cells and settings.enable_conserve_energy and settings.enable_tke
    assert not settings.enable_tke_positive_diffusion
    assert settings.dt_mom == native["settings"]["dt_mom"]
    target = captured["target"]
    x, y = target["owned_x"], target["owned_y"]
    cell, level = (x + 2, y + 2), layer["level_bottom_up"]
    owned = (slice(2, -2), slice(2, -2))
    report.update(target=target, level=level, dt=settings.dt_mom)
    allocation = jax.jit(redistribute)
    for label, item in daily["paths"].items():
        archived_path = archived["paths"][label]
        assert item["controls"] == archived_path["controls"]
        row = dict(day=0, replay_day=None)
        report["paths"][label] = row
        checkpoint = item["array"]
        assert sha256(ROOT / checkpoint["path"]) == checkpoint["sha256"]
        with np.load(ROOT / checkpoint["path"], allow_pickle=False) as data:
            known_temperature = data["temperature"][:, x, y]
            known_mixing = data["vertical_mixing"][:, x, y]
        carry, parameters = ocean.controls(response.full(jnp.asarray(item["controls"], dtype=jnp.float64)), phase_days=0)
        prepared.check_status(carry)
        assert all(hashlib.sha256(np.ascontiguousarray(carry.variables.get(name))).hexdigest() == digest
                   for name, digest in weights["paths"][label]["geometry_digests"].items())
        for day in range(1, spec["horizon"] + 1):
            report["new_ocean_steps"] += 1
            assert report["new_ocean_steps"] <= spec["budget"]["native_steps"]
            before = carry.variables
            carry, _ = prepared.step(carry, parameters=parameters)
            prepared.check_status(carry)
            after = carry.variables
            assert float(after.temp[cell + (level, int(after.tau))]) == known_temperature[day]
            assert float(after.dtemp_vmix[cell + (level,)]) * settings.dt_tracer == known_mixing[day - 1]
            if day == 10:
                expected = next(frame["field_digests"] for frame in archived_path["boundaries"] if frame["day"] == day)
                hashes = {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest() for name, value in after.items()}
                assert len(hashes) == 137 and hashes == expected
                row["replay_day"] = day
            row["day"] = day
            write(output, report)
        known = native["paths"][label]["captures"]["17"]
        prior = np.asarray(before.tke[owned + (slice(None), int(before.tau))])
        np.testing.assert_array_equal(prior[x, y], known["input_tke"])
        np.testing.assert_array_equal(np.asarray(after.tke[cell + (slice(None), int(after.tau))]), known["final_tke"])
        mask_w = np.asarray(before.maskW[owned])
        dzw = np.asarray(before.dzw)
        nominal = dzw.copy()
        nominal[-1] *= 0.5
        area = np.asarray(before.area_t[owned])
        zt = np.asarray(before.zt)
        depth = np.asarray(before.ht[owned])
        volume = area[..., None] * nominal * mask_w
        width = np.maximum(0, nominal - np.maximum(0, -depth[..., None] - zt)) * mask_w
        scaled = prior * width / nominal
        legacy = np.asarray(after.P_diss_adv[owned])
        np.testing.assert_array_equal(legacy[x, y], known["P_diss_adv"])
        power = float(np.sum(volume.astype(np.longdouble) * legacy))
        assert power == known["allocated_power_m5_s3"]
        report["isolated_allocation_calls"] += 1
        bounded = np.asarray(allocation(power, jnp.asarray(scaled), jnp.asarray(volume), settings.dt_mom))
        assert np.isfinite(bounded).all()
        path = output.with_name(label + ".npz")
        with path.open("xb") as stream:
            np.savez_compressed(stream, prior=prior, area=area, dzw=dzw, mask_w=mask_w, zt=zt, depth=depth,
                                legacy=legacy, bounded=bounded)
        row.update(power=power, array=dict(path=str(path.relative_to(ROOT)), sha256=sha256(path)))
        write(output, report)
    report.update(status="verified_frozen_allocation_capture", runtime=runtime,
                  seconds=time.monotonic()-started, producer_sha256=sha256(Path(__file__)))
    write(output, report)


def launch(spec, checkout, assets):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    regular, *_, prior = fixed_evidence(spec)
    source, _, _ = fixed_inputs(regular)
    budget = spec["budget"]
    head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    assert head == source["published_research_head"]
    assert not subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain"], text=True)
    (extension,) = (checkout / "veros/core/special").glob("tdma_cuda_*.so")
    assert sha256(extension) == source["gpu_extension_sha256"]
    assert sha256(checkout / "veros/core/tke_energy.py") == prior["allocation_source_sha256"]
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
