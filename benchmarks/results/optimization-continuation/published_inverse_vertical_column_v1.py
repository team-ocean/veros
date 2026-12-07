"""Capture matched native columns around the localized vertical mixing gap."""

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from published_directional_ordinary_v1 import read, write
from published_directional_v1 import ROOT, sha256
from published_inverse_layer_budget_v1 import fixed_evidence as budget_evidence
from published_inverse_ordinary_v1 import fixed_inputs


PREFIX = "published-inverse-vertical-column-v1"


def fixed_evidence(spec):
    budget = read(spec["budget_decision"], spec["budget_decision_sha256"])
    assert budget["status"] == "verified_layer_budget" and budget["dominant_operator"] == "vertical_mixing"
    assert budget["largest_daily_change"]["day"] == 18
    layer_spec = read(spec["budget_specification"], spec["budget_specification_sha256"])
    ordinary_spec, layer, archived, weights = budget_evidence(layer_spec)
    evidence_path = "published-inverse-layer-budget-v1/result.json"
    daily = read(evidence_path, budget["sources"][evidence_path])
    assert daily["status"] == "verified_daily_layer_replay" and daily["new_ocean_steps"] == 100
    return ordinary_spec, layer, archived, weights, budget, daily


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
    ordinary_spec, layer, archived, weights, budget, daily = fixed_evidence(spec)
    source, _, _ = fixed_inputs(ordinary_spec)
    runtime = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert runtime == source["runtime"] and jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    report = dict(status="running", new_ocean_steps=0, new_ocean_products=0, paths={})
    write(output, report)
    ocean = ResearchOcean(dict(archived["config"], artifact_directory=str(output.parent)), CASES[ordinary_spec["case"]])
    response = Response(ocean, ordinary_spec["control_indices"], ocean.config)
    prepared = ocean.prepared
    settings = prepared._template.settings
    assert settings.enable_neutral_nonstable_zero_slope and settings.enable_neutral_diffusion and settings.enable_skew_diffusion
    assert not settings.enable_hor_diffusion and not settings.enable_biharmonic_mixing and not settings.enable_tempsalt_sources
    assert settings.dt_tracer == 86400 and not ocean.sim._plugin_interfaces
    target = budget["largest_signed_operator_cells"][0]
    x, y = target["owned_x"], target["owned_y"]
    cell = x + 2, y + 2
    level = layer["level_bottom_up"]
    report.update(target=target, level=level, dt=settings.dt_tracer,
                  settings={name: getattr(settings, name) for name in (
                      "AB_eps", "kappaM_max", "kappaM_min", "c_k", "kappaH_min", "enable_idemix",
                      "tke_mxl_choice", "enable_Prandtl_tke", "Prandtl_tke0", "enable_kappaH_profile",
                      "mxl_min", "pi")})
    for label, item in daily["paths"].items():
        archived_path = archived["paths"][label]
        assert item["controls"] == archived_path["controls"]
        row = dict(day=0, replay_days=[], captures={})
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
        assert float((before.xt[cell[0]] + 180) % 360 - 180) == target["lon"]
        assert float(before.yt[cell[1]]) == target["lat"]
        for day in range(1, max(spec["replay_days"]) + 1):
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
                capture = {name: np.asarray(after.get(name)[cell]).tolist() for name in (
                    "hfacT", "maskT", "maskW", "kbot", "kappaH", "kappaM", "sqrttke", "mxl",
                    "Prandtlnumber", "dtemp_iso", "dtemp_vmix", "forc_temp_surface")}
                capture.update({name: np.asarray(after.get(name)).tolist() for name in ("dzt", "dzw", "zw")})
                capture.update(
                    old_temperature=np.asarray(before.temp[cell + (slice(None), old_tau)]).tolist(),
                    final_temperature=np.asarray(after.temp[cell + (slice(None), tau)]).tolist(),
                    advection_current=np.asarray(after.dtemp[cell + (slice(None), old_tau)]).tolist(),
                    advection_previous=np.asarray(after.dtemp[cell + (slice(None), previous)]).tolist(),
                    input_tke=np.asarray(before.tke[cell + (slice(None), old_tau)]).tolist(),
                    input_nsqr=np.asarray(before.Nsqr[cell + (slice(None), old_tau)]).tolist(),
                    input_momentum_dissipation=np.asarray(before.K_diss_v[cell]).tolist(),
                )
                row["captures"][str(day)] = capture
            if day in spec["replay_days"]:
                target_hashes = next(item["field_digests"] for item in archived_path["boundaries"] if item["day"] == day)
                hashes = {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest() for name, value in after.items()}
                assert len(hashes) == 137 and hashes == target_hashes
                row["replay_days"].append(day)
            row["day"] = day
            before = after
            write(output, report)
    report.update(status="verified_native_column_capture", runtime=runtime, seconds=time.monotonic() - started,
                  producer_sha256=sha256(Path(__file__)))
    write(output, report)


def launch(spec, checkout, assets):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    ordinary_spec, *_ = fixed_evidence(spec)
    source, _, _ = fixed_inputs(ordinary_spec)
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
    specification = read(f"{PREFIX}-specification.json")
    assert sha256(Path(__file__)) == specification["producer_sha256"]
    if sys.argv[1] == "--worker":
        worker(specification, Path(sys.argv[2]))
    else:
        launch(specification, *(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
