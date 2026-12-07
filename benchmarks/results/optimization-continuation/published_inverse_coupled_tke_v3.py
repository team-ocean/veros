"""Compare two native TKE policies from the same incoming day-17 state."""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from published_directional_ordinary_v1 import read, write
from published_geometry_anchor_v1 import PAYLOAD, ROOT, evidence, sha256


PREFIX = "published-inverse-coupled-tke-v3"


def inputs(spec):
    anchor = read(spec["anchor"], spec["anchor_sha256"])
    assert anchor["status"] == "verified_fresh_process_geometry_anchor"
    anchor_name = "published-geometry-anchor-v1-specification.json"
    capture_name = "published-geometry-anchor-v1-capture/result.json"
    anchor_spec = read(anchor_name, anchor["sources"][anchor_name])
    capture = read(capture_name, anchor["sources"][capture_name])
    native_name = "published-inverse-tke-source-v1/result.json"
    column_name = "published-inverse-vertical-column-v1/result.json"
    frozen = read(spec["prior"], spec["prior_sha256"])
    assert frozen["status"] == "verified_optional_frozen_column"
    native = read(native_name, frozen["sources"][native_name])
    closure = read(spec["closure"], spec["closure_sha256"])
    column = read(column_name, closure["sources"][column_name])
    assert native["target"] == column["target"] and anchor_spec["path"] == spec["path"]
    assert anchor["payload"] == capture["payload"] and anchor_spec["anchor_day"] == spec["anchor_day"]
    return capture, evidence(anchor_spec), native, column


def worker(spec, output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import numpy as np
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros.core.special import tdma_

    started = time.monotonic()
    capture, (regular, source, original, path), native, column = inputs(spec)
    runtime = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert runtime == source["runtime"] and jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    report = dict(status="running", new_ocean_steps=0, runtime=runtime, phase="setup")
    write(output, report)
    ocean = ResearchOcean(dict(original["config"], artifact_directory=str(output.parent)), CASES[regular["case"]])
    standard = ocean.prepared
    template = ocean.initial
    settings = ocean.sim.state.settings
    flag = "enable_tke_positive_diffusion"
    assert settings.enable_partial_cells and settings.enable_tke and settings.enable_conserve_energy
    assert settings.enable_kappaH_profile and not getattr(settings, flag)

    @contextmanager
    def tke_policy(enabled):
        with settings.unlock():
            setattr(settings, flag, enabled)
        try:
            yield
        finally:
            with settings.unlock():
                setattr(settings, flag, False)

    with tke_policy(True):
        optional = ocean.sim.prepare_integrator(record_diagnostics=(), checkpoint=True)
        optional.check_configuration()
    original_settings = standard._template.settings
    optional_settings = optional._template.settings
    assert [name for name, value in original_settings.items() if getattr(optional_settings, name) != value] == [flag]
    assert not getattr(original_settings, flag) and getattr(optional_settings, flag)
    optional_template = optional.pack(ocean.sim.state)
    leaves, structure = jax.tree.flatten(template)
    assert jax.tree.structure(optional_template) == structure
    assert list(template.variables.fields()) == capture["variable_names"]

    def schema(values):
        return [[list(value.shape), np.dtype(value.dtype).str] for value in values]

    assert schema(leaves) == schema(jax.tree.leaves(optional_template)) == capture["schema"]
    assert PAYLOAD.stat().st_size == capture["payload"]["bytes"] and sha256(PAYLOAD) == capture["payload"]["sha256"]
    with np.load(PAYLOAD, allow_pickle=False) as archive:
        keys = [f"leaf_{i}" for i in range(len(leaves))]
        assert archive.files == keys
        arrays = [archive[key] for key in keys]
        assert schema(arrays) == capture["schema"]
        carry = jax.tree.unflatten(structure, [jax.device_put(value) for value in arrays])
    del arrays
    day10, common_day, end_day = (spec[name] for name in ("anchor_day", "common_day", "end_day"))
    assert int(carry.variables.itt) == day10
    standard.check_status(carry)
    hashes = {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest() for name, value in carry.variables.items()}
    expected = next(frame["field_digests"] for frame in path["boundaries"] if frame["day"] == day10)
    assert hashes == expected and len(hashes) == 137
    report.update(anchor_bitwise_fields=len(hashes), phase="common_prefix")
    write(output, report)

    def step(prepared, state, day):
        assert report["new_ocean_steps"] < spec["budget"]["native_steps"]
        result, _ = prepared.step(state, parameters=capture["parameters"])
        report["new_ocean_steps"] += 1
        report["last_call"] = dict(day=day, failure_code=int(result.failure_code), failed_iteration=int(result.failed_iteration))
        write(output, report)
        prepared.check_status(result)
        assert int(result.variables.itt) == day
        return result

    for day in range(day10 + 1, common_day + 1):
        carry = step(standard, carry, day)

    target = native["target"]
    x, y = target["owned_x"], target["owned_y"]
    owned = (slice(2, -2), slice(2, -2))
    v = carry.variables
    wet_t = np.asarray(v.maskT[owned])
    wet_w = np.asarray(v.maskW[owned])
    zw, zt, dzw = (np.asarray(v.get(name)) for name in ("zw", "zt", "dzw"))
    area, depth = (np.asarray(v.get(name)[owned]) for name in ("area_t", "ht"))
    fields = dict(maskT=wet_t, maskW=wet_w, zw=zw, zt=zt, dzw=dzw, area=area, depth=depth)
    native_days = native["paths"][spec["path"]]["captures"]
    column_days = column["paths"][spec["path"]]["captures"]
    np.testing.assert_array_equal(np.asarray(v.tke[owned + (Ellipsis, int(v.tau))])[x, y],
                                  native_days[str(common_day + 1)]["input_tke"])
    report["settings"] = {key: getattr(settings, key) for key in ("kappaH_min", "pi", "dt_tracer", "dt_mom")}
    for label, prepared in (("standard", standard), ("optional", optional)):
        with tke_policy(label == "optional"):
            prepared.check_configuration()
            report["phase"] = label
            branch = carry
            for day in range(common_day + 1, end_day + 1):
                branch = step(prepared, branch, day)
                v = branch.variables
                tau = int(v.tau)
                active = dict(kappaH=np.asarray(v.kappaH[owned]), tke=np.asarray(v.tke[owned + (Ellipsis, tau)]),
                              temp=np.asarray(v.temp[owned + (Ellipsis, tau)]), dtemp_vmix=np.asarray(v.dtemp_vmix[owned]),
                              P_diss_adv=np.asarray(v.P_diss_adv[owned]))
                assert all(np.isfinite(value).all() for value in active.values())
                np.testing.assert_array_equal(np.asarray(v.maskT[owned]), wet_t)
                np.testing.assert_array_equal(np.asarray(v.maskW[owned]), wet_w)
                np.testing.assert_array_equal(np.asarray(v.ht[owned]), depth)
                if label == "standard":
                    for name in ("kappaH", "dtemp_vmix"):
                        np.testing.assert_array_equal(active[name][x, y], column_days[str(day)][name])
                    np.testing.assert_array_equal(active["temp"][x, y], column_days[str(day)]["final_temperature"])
                    np.testing.assert_array_equal(active["tke"][x, y], column_days[str(day + 1)]["input_tke"])
                    if str(day) in native_days:
                        np.testing.assert_array_equal(active["tke"][x, y], native_days[str(day)]["final_tke"])
                        np.testing.assert_array_equal(active["P_diss_adv"][x, y], native_days[str(day)]["P_diss_adv"])
                fields.update((f"{label}_{day}_{name}", value) for name, value in active.items())
    assert report["new_ocean_steps"] == spec["budget"]["native_steps"]
    data = output.with_name("comparison.npz")
    with data.open("xb") as stream:
        np.savez_compressed(stream, **fields)
    report.update(status="completed_coupled_tke_comparison", payload=sha256(data), target=target,
                  level=native["level"], specification_sha256=sha256(ROOT / f"{PREFIX}-specification.json"),
                  producer_sha256=sha256(Path(__file__)), seconds=time.monotonic()-started)
    write(output, report)


def launch(spec, checkout, assets):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    _, (_, source, _, _), _, _ = inputs(spec)
    budget = spec["budget"]
    head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    assert head == source["published_research_head"]
    assert not subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain"], text=True)
    (extension,) = (checkout / "veros/core/special").glob("tdma_cuda_*.so")
    assert sha256(extension) == source["gpu_extension_sha256"]
    assert all(sha256(assets / name) == digest for name, digest in source["inputs"].items())
    assert psutil.virtual_memory().available/2**20 >= budget["process_memory_mib"] + budget["reserve_mib"]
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
