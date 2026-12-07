"""Replay the source event without changing the native TKE trajectory."""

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
from published_inverse_vertical_column_v1 import fixed_evidence as column_evidence


PREFIX = "published-inverse-tke-source-v1"
ENERGY = ("K_diss_v", "P_diss_v", "P_diss_adv", "P_diss_nonlin", "eke_diss_tke", "eke_diss_iw", "K_diss_bot")


def fixed_evidence(spec):
    closure = read(spec["closure"], spec["closure_sha256"])
    column = read(spec["column"], spec["column_sha256"])
    assert closure["status"] == "verified_local_tke_diffusivity_mechanism" and column["dominant_block"] == "diffusivity"
    column_spec = read("published-inverse-vertical-column-v1-specification.json", spec["column_specification_sha256"])
    regular, layer, archived, weights, _, daily = column_evidence(column_spec)
    capture_name = "published-inverse-vertical-column-v1/result.json"
    capture = read(capture_name, column["sources"][capture_name])
    return regular, layer, archived, weights, daily, closure, capture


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

    started = time.monotonic()
    regular, layer, archived, weights, daily, _, captured = fixed_evidence(spec)
    source, _, _ = fixed_inputs(regular)
    runtime = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert runtime == source["runtime"] and jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    report = dict(status="running", new_ocean_steps=0, new_ocean_products=0, paths={})
    write(output, report)
    ocean = ResearchOcean(dict(archived["config"], artifact_directory=str(output.parent)), CASES[regular["case"]])
    response = Response(ocean, regular["control_indices"], ocean.config)
    prepared = ocean.prepared
    settings = prepared._template.settings
    assert settings.enable_partial_cells and settings.enable_conserve_energy and settings.enable_tke and settings.enable_eke
    assert settings.enable_tke_superbee_advection and not settings.enable_tke_upwind_advection
    assert not settings.enable_tke_positive_diffusion and not settings.enable_tke_hor_diffusion and not settings.enable_idemix
    assert not ocean.sim._plugin_interfaces
    target = captured["target"]
    x, y = target["owned_x"], target["owned_y"]
    cell, level = (x + 2, y + 2), layer["level_bottom_up"]
    owned = (slice(2, -2), slice(2, -2))
    report.update(target=target, level=level, settings={name: getattr(settings, name) for name in (
        "dt_mom", "dt_tracer", "AB_eps", "c_eps", "alpha_tke", "enable_store_cabbeling_heat")})
    for label, item in daily["paths"].items():
        archived_path = archived["paths"][label]
        assert item["controls"] == archived_path["controls"]
        row = dict(day=0, replay_day=None, captures={})
        report["paths"][label] = row
        checkpoint = item["array"]
        assert sha256(ROOT / checkpoint["path"]) == checkpoint["sha256"]
        with np.load(ROOT / checkpoint["path"], allow_pickle=False) as data:
            known_temperature = data["temperature"][:, x, y]
            known_mixing = data["vertical_mixing"][:, x, y]
        carry, parameters = ocean.controls(response.full(jnp.asarray(item["controls"], dtype=jnp.float64)), phase_days=0)
        prepared.check_status(carry)
        before = carry.variables
        assert all(hashlib.sha256(np.ascontiguousarray(before.get(name))).hexdigest() == digest
                   for name, digest in weights["paths"][label]["geometry_digests"].items())
        for day in range(1, spec["horizon"] + 1):
            report["new_ocean_steps"] += 1
            assert report["new_ocean_steps"] <= spec["budget"]["native_steps"]
            carry, _ = prepared.step(carry, parameters=parameters)
            prepared.check_status(carry)
            after = carry.variables
            tau, old_tau, previous = int(after.tau), int(before.tau), int(before.taum1)
            assert (int(after.taum1), int(after.taup1)) == (old_tau, previous)
            assert float(after.temp[cell + (level, tau)]) == known_temperature[day]
            assert float(after.dtemp_vmix[cell + (level,)]) * settings.dt_tracer == known_mixing[day - 1]
            if day in spec["capture_days"]:
                capture = {name: np.asarray(after.get(name)[cell]).tolist() for name in (*ENERGY,
                    "kbot", "maskW", "ht", "kappaM", "sqrttke", "mxl", "forc_tke_surface", "tke_surf_corr", "tke_diss")}
                capture.update({name: np.asarray(after.get(name)).tolist() for name in ("dzt", "dzw", "zt")})
                for name, array, slot in (
                    ("input_tke", before.tke, old_tau), ("final_tke", after.tke, tau),
                    ("advection_current", after.dtke, old_tau), ("advection_previous", after.dtke, previous),
                ):
                    capture[name] = np.asarray(array[cell + (slice(None), slot)]).tolist()
                old_supported = np.asarray(before.tke[owned + (slice(None), old_tau)]) > 0
                redistribution = np.asarray(after.P_diss_adv[owned])
                rate = redistribution[x, y, -1]
                assert np.all(redistribution[..., -1] == rate)
                np.testing.assert_array_equal(redistribution[..., :-1], rate * old_supported[..., :-1])
                nominal = np.asarray(after.dzw).copy()
                nominal[-1] *= 0.5
                volume = np.asarray(after.area_t[owned])[..., None] * nominal * np.asarray(after.maskW[owned])
                eligible = old_supported.copy()
                eligible[..., -1] = True
                support_volume = np.sum((volume * eligible).astype(np.longdouble))
                received = np.sum(volume.astype(np.longdouble) * redistribution)
                np.testing.assert_allclose(received, support_volume * rate, rtol=1e-14)
                capture.update(redistributed_rate=float(rate), recipient_volume_m3=float(support_volume),
                               allocated_power_m5_s3=float(received), recipient_count=int(np.count_nonzero((volume > 0) & eligible)))
                row["captures"][str(day)] = capture
            if day == 17:
                np.testing.assert_array_equal(row["captures"]["17"]["input_tke"], captured["paths"][label]["captures"]["17"]["input_tke"])
                np.testing.assert_array_equal(row["captures"]["17"]["final_tke"], captured["paths"][label]["captures"]["18"]["input_tke"])
            if day == 10:
                expected = next(item["field_digests"] for item in archived_path["boundaries"] if item["day"] == 10)
                hashes = {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest() for name, value in after.items()}
                assert len(hashes) == 137 and hashes == expected
                row["replay_day"] = day
            row["day"] = day
            before = after
            write(output, report)
    report.update(status="verified_native_tke_capture", runtime=runtime, seconds=time.monotonic() - started,
                  producer_sha256=sha256(Path(__file__)))
    write(output, report)


def launch(spec, checkout, assets):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    regular, *_ = fixed_evidence(spec)
    source, _, _ = fixed_inputs(regular)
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
