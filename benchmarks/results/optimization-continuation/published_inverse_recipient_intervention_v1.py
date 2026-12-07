"""Replay one archived TKE redistribution event with a single recipient excluded."""

import ast
from contextlib import contextmanager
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
from published_inverse_ordinary_v1 import training_observations
from published_inverse_switch_transfer_v1 import reference


PREFIX = "published-inverse-recipient-intervention-v1"


def inputs(spec):
    transfer = read(spec["transfer"]["path"], spec["transfer"]["sha256"])
    transfer_name = "published-inverse-switch-transfer-v1-specification.json"
    _, _, window_spec, single, _ = reference(read(transfer_name, transfer["sources"][transfer_name]))
    assert spec["focal_index"] == window_spec["focal_index"]
    return anchored(single)


def hashes(carry):
    import numpy as np

    return {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest() for name, value in carry.variables.items()}


@contextmanager
def exclude_recipient(spec, focus):
    from veros.core import thermodynamics

    source = Path(thermodynamics.__file__)
    assert sha256(source) == spec["thermodynamics_sha256"]
    original = thermodynamics.advect_temp_salt_enthalpy
    tree = ast.parse(source.read_text())
    (kernel,) = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == original.__name__]
    (allocation,) = [
        node for node in ast.walk(kernel)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "tke_mask"
    ]
    assert ast.unparse(allocation.value) == "vs.tke[2:-2, 2:-2, :-1, vs.tau] > 0.0"
    x, y, z = focus
    allocation.value = ast.copy_location(
        ast.parse(
            f"update({ast.unparse(allocation.value)}, at[{x-2}, {y-2}, {z}], "
            f"(vs.tke[{x}, {y}, {z}, vs.tau] > 0.0) & (vs.itt != {spec['day'] - 1}))",
            mode="eval",
        ).body,
        allocation.value,
    )
    namespace = vars(thermodynamics).copy()
    module = ast.fix_missing_locations(ast.Module(body=[kernel], type_ignores=[]))
    exec(compile(module, source, "exec"), namespace)
    thermodynamics.advect_temp_salt_enthalpy = namespace[original.__name__]
    try:
        yield ast.unparse(allocation)
    finally:
        thermodynamics.advect_temp_salt_enthalpy = original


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
    capture, (regular, source, archived, path) = inputs(spec)
    runtime = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert runtime == source["runtime"] and jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    assert sha256(Path(tdma_cuda_.__file__)) == source["gpu_extension_sha256"]

    ocean = ResearchOcean(dict(archived["config"], artifact_directory=str(output.parent)), CASES[regular["case"]])
    prepared = ocean.prepared
    settings = prepared._template.settings
    assert settings.enable_conserve_energy and settings.enable_tke and settings.enable_kappaH_profile
    assert not settings.enable_tke_positive_diffusion
    assert list(ocean.initial.variables.fields()) == capture["variable_names"]
    with np.load(PAYLOAD, allow_pickle=False) as archive:
        arrays = [archive[f"leaf_{i}"] for i in range(len(capture["schema"]))]
        assert [[list(value.shape), value.dtype.str] for value in arrays] == capture["schema"]
        anchor = jax.tree.unflatten(jax.tree.structure(ocean.initial), [jax.device_put(value) for value in arrays])
    del arrays
    parameters = prepared.validate_parameters(
        {key: jnp.asarray(value, dtype=jnp.float64) for key, value in capture["parameters"].items()}
    )

    def integrator(prepared):
        return CheckpointedIntegrator(prepared, terminal_objective=lambda carry: jnp.asarray(0.0))

    original = integrator(prepared)
    expected = {frame["day"]: frame for frame in path["boundaries"]}
    assert hashes(anchor) == expected[10]["field_digests"] and int(anchor.variables.itt) == 10
    assert np.array_equal(training_observations(ocean, anchor, CP),
                          np.asarray(expected[10]["reference_observations"], dtype=np.longdouble))
    report = dict(status="running", new_ocean_steps=0, runtime=runtime, anchor_fields=len(hashes(anchor)), lanes={})
    write(output, report)

    def advance(driver, carry, day):
        assert report["new_ocean_steps"] < spec["budget"]["maximum_native_steps"]
        assert int(carry.variables.itt) == day - 1
        carry = driver._forward(carry, parameters, {})[0]
        prepared.check_status(carry)
        assert int(carry.variables.itt) == day
        report["new_ocean_steps"] += 1
        return carry

    intervention_day = spec["day"]
    focus = tuple(spec["focal_index"])
    incoming = anchor
    for day in range(11, intervention_day):
        incoming = advance(original, incoming, day)
    report["shared_input_field_digests"] = hashes(incoming)
    vs = incoming.variables
    geometry_names = ("area_t", "hfacT", "hfacV", "maskV", "dzt", "dxt", "zt", "cosu", "kbot", "maskT", "maskW", "dzw")
    data = {name: np.asarray(vs.get(name)) for name in geometry_names}
    section = ocean.section
    slots = [*range(2 * ocean.nz), ocean.heat_transport_index, ocean.amoc_index]
    data.update(north=np.asarray(ocean.north), atlantic=np.asarray(ocean.atlantic), section=section,
                cp=CP, reference_density=settings.rho_0, scales=np.asarray(ocean.observation_scales)[slots],
                initial_observations=training_observations(ocean, anchor, CP),
                incoming_tke=np.asarray(vs.tke[2:-2, 2:-2, :, int(vs.tau)]))
    assert float(vs.tke[focus + (int(vs.tau),)]) == spec["incoming_focal_tke"]
    control = advance(original, incoming, intervention_day)
    with exclude_recipient(spec, focus) as edit:
        report["recipient_mask_expression"] = edit
        patched = ocean.sim.prepare_integrator(record_diagnostics=prepared.record_diagnostics, checkpoint=True)
        changed = advance(integrator(patched), incoming, intervention_day)
        jax.block_until_ready(changed)
    assert hashes(incoming) == report["shared_input_field_digests"]
    for key, carry in (("control", control), ("excluded", changed)):
        vs = carry.variables
        data[f"{key}_allocation"] = np.asarray(vs.P_diss_adv[2:-2, 2:-2])
        rows = report["lanes"][key] = dict(
            post_allocation_tke=float(vs.tke[focus + (int(vs.tau),)]),
            day17_kappa_h=float(vs.kappaH[focus]),
            observations={},
        )
        for day in range(intervention_day + 1, 31):
            carry = advance(original, carry, day)
            vs = carry.variables
            if day == intervention_day + 1:
                rows["day18_kappa_h"] = float(vs.kappaH[focus])
            if day not in (20, 30):
                continue
            if key == "control":
                assert hashes(carry) == expected[day]["field_digests"]
            for name in geometry_names:
                np.testing.assert_array_equal(np.asarray(vs.get(name)), data[name])
            tau = int(vs.tau)
            for field in ("temp", "salt"):
                data[f"{key}_{day}_{field}"] = np.asarray(vs.get(field)[2:-2, 2:-2, :, tau])
            data[f"{key}_{day}_v"] = np.asarray(vs.v[2:-2, section, :, tau])
            data[f"{key}_{day}_b1"] = np.asarray(vs.B1_gm[2:-2, section])
            rows["observations"][str(day)] = [str(x) for x in training_observations(ocean, carry, CP)]
            write(output, report)
    payload = output.with_name("observations.npz")
    with payload.open("xb") as stream:
        np.savez_compressed(stream, **data)
    assert payload.stat().st_size <= spec["budget"]["maximum_payload_bytes"]
    assert report["new_ocean_steps"] == spec["budget"]["maximum_native_steps"]
    report.update(status="completed_recipient_intervention", payload_sha256=sha256(payload),
                  specification_sha256=sha256(ROOT / f"{PREFIX}-specification.json"),
                  producer_sha256=sha256(Path(__file__)), seconds=time.monotonic() - started)
    write(output, report)


def launch(spec, checkout, assets):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    _, (_, source, _, _) = inputs(spec)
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
    assert not output.parent.exists() and not destination.exists()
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
