"""Reproduce the original prepared global map and retain its reconstructed input."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

from published_directional_ordinary_v1 import read, write
from published_geometry_anchor_v1 import ROOT, sha256


PREFIX = "global-adjustment-phase-zero-v2"
REPO = ROOT.parents[2]


def references(spec):
    parent = read(spec["parent"], spec["parent_sha256"])
    assert parent["restart_map_bitwise_equal"] and parent["native_product_verified"]
    assert parent["initial_state_residual"] > parent["root_acceptance_threshold"]
    snapshot = Path(parent["provenance"]["source_snapshot"])
    sources = parent["provenance"]["source_sha256"]
    assert hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest() == snapshot.stem
    assert sha256(snapshot) == spec["snapshot_sha256"]
    restart = Path(parent["restart"]["path"])
    assert sha256(restart) == parent["restart"]["sha256"]
    return parent, snapshot, restart


def worker(spec, output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros.ocean_response import OceanMap
    from veros.routines import tracing_context

    started = time.monotonic()
    stage = dict(status="running", new_ocean_steps=0, new_ocean_products=0)
    write(output, dict(stage, phase="setup"))
    parent, _, restart = references(spec)
    assert jax.default_backend() == "gpu"
    assert jax.__version__ == parent["provenance"]["versions"]["jax"]
    assert np.__version__ == parent["provenance"]["versions"]["numpy"]
    assert sys.version == parent["provenance"]["python"]
    config = dict(parent["config"], artifact_directory=str(output.parent))
    ocean = ResearchOcean(config, CASES["geometry_equilibrium"])
    _, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    model = OceanMap(ocean.prepared, parameters, ocean.observe, period_steps=1, phases=(), ram_checkpoints=4)
    assert model.equilibrium_transpose is None and not model.compiled_cycles
    with np.load(restart, allow_pickle=False) as archive:
        state, inputs, expected = (archive[name] for name in ("state", "inputs", "value"))
    write(output, dict(stage, phase="construct"))
    reference, reference_parameters = model.inputs.unpack(inputs)
    constructed, native_parameters = model.construct(state, inputs)
    assert set(reference_parameters) == set(native_parameters)
    for name in reference_parameters:
        np.testing.assert_array_equal(native_parameters[name], reference_parameters[name])
    clocks = {name: int(constructed.variables.get(name)) for name in ("time", "itt", "tau", "taum1", "taup1")}
    assert clocks == dict(time=0, itt=3, tau=0, taum1=1, taup1=2)
    settings = ocean.prepared._template.settings
    assert settings.eq_of_state_type == 5 and settings.enable_partial_cells and settings.enable_cyclic_x
    assert not settings.enable_streamfunction
    partition_ref = next(item for item in parent["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json")
    partition = read(Path(partition_ref["path"]).name, partition_ref["sha256"])["fields"]
    fields = []
    arrays = {}
    vs = constructed.variables
    for (name, indices, scale), item in zip(model.state.fields, partition, strict=True):
        assert (name, len(indices), scale) == (item["field"], item["coordinates"], item["physical_scale"])
        mask = vs.__metadata__[name].get_mask(settings, vs)
        assert mask is not None
        arrays[f"constructed_{name}"] = np.asarray(vs.get(name))
        arrays[f"mask_{name}"] = np.asarray(mask)
        fields.append(dict(field=name, coordinates=len(indices), scale=scale,
                           mask_dims=np.ndim(mask), history="timesteps" in vs.__metadata__[name].dims))
    for name in ("area_t", "hu", "hv", "dzw", "zt", "maskT", "maskW", "taux", "tauy",
                 "research_wind_mean", "research_wind_seasonal", "rho", "Hd", "int_drhodT", "int_drhodS", "Nsqr"):
        arrays[name] = np.asarray(vs.get(name))
    arrays["reference_psi"] = np.asarray(reference.variables.psi)
    arrays.update({f"reference_{name}": np.asarray(reference.variables.get(name)) for name in ("rho", "Nsqr")})
    write(output, dict(stage, phase="mapping"))
    replay = np.asarray(model.mapping(state, inputs))
    stage["new_ocean_steps"] = 1
    write(output, dict(stage, phase="mapped"))
    np.testing.assert_array_equal(replay, expected)
    residual = float(np.max(np.abs(replay - state)))
    assert residual == parent["initial_state_residual"]
    arrays["packed_replay"] = replay

    shell = ocean.prepared._make_state(vs, native_parameters)
    write(output, dict(stage, phase="forcing"))
    with tracing_context():
        ocean.sim.set_forcing(shell)
    for name in ("surface_taux", "surface_tauy"):
        arrays[name] = np.asarray(shell.variables.get(name))
    payload = output.with_name("phase-zero.npz")
    with payload.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    assert payload.stat().st_size <= spec["budget"]["payload_bytes"]
    write(output, dict(
        status="reproduced_original_phase_zero_mapping", new_ocean_steps=1, new_ocean_products=0, archive_fields=fields,
        clocks=clocks, root_residual=residual, state_coordinates=model.state.size, settings=dict(grav=settings.grav, rho_0=settings.rho_0),
        payload_sha256=sha256(payload), specification_sha256=sha256(ROOT / f"{PREFIX}-specification.json"),
        producer_sha256=sha256(Path(__file__)), seconds=time.monotonic() - started,
    ))


def launch(spec):
    import psutil
    from benchmarks.ad_demos.baseline import guarded

    parent, snapshot, _ = references(spec)
    budget = spec["budget"]
    prov = parent["provenance"]
    dest = ROOT / f"{PREFIX}-guard.json"
    output = ROOT / PREFIX / "native.json"
    assert not any(path.exists() for path in (dest, dest.with_suffix(".log"), output.parent))
    assert psutil.virtual_memory().available >= (budget["memory_mib"] + budget["reserve_mib"]) * 2**20
    free = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True))
    assert free >= 7000
    for pid in subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).split():
        try:
            args = psutil.Process(int(pid)).cmdline()
        except psutil.NoSuchProcess:
            continue
        assert all("veros" not in arg and "optimization-continuation" not in arg for arg in args), pid
    output.parent.mkdir()
    with tempfile.TemporaryDirectory(prefix="veros-phase-zero-") as directory:
        checkout = Path(directory)
        with ZipFile(snapshot) as source:
            for name, digest in prov["source_sha256"].items():
                data = source.read(name)
                assert hashlib.sha256(data).hexdigest() == digest
                path = checkout / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        for name, digest in prov["native_extensions"].items():
            source = REPO / name
            assert sha256(source) == digest
            shutil.copyfile(source, checkout / name)
        manifest = Path("veros/setups/global_4deg/assets.json")
        documented = {key: {name: item[name] for name in ("url", "md5")} for key, item in prov["assets"].items()}
        assert json.loads((REPO / manifest).read_text()) == documented
        shutil.copyfile(REPO / manifest, checkout / manifest)
        assets = checkout / "assets"
        for item in prov["assets"].values():
            source = Path(item["path"])
            assert sha256(source) == item["sha256"]
            target = assets / source.parent.name / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        os.sched_setaffinity(0, prov["cpu_affinity"])
        os.environ.update(
            PYTHONPATH=str(checkout), VEROS_ASSET_DIR=str(assets), VEROS_USE_SPECIAL_TDMA="1",
            JAX_PLATFORMS="cuda,cpu", JAX_ENABLE_COMPILATION_CACHE="false",
            XLA_FLAGS="--xla_gpu_deterministic_ops=true", XLA_PYTHON_CLIENT_PREALLOCATE="false",
            OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        )
        cwd = Path.cwd()
        try:
            os.chdir(checkout)
            command = [sys.executable, str(Path(__file__)), "--worker", str(output)]
            measured = guarded(command, dest, timeout=budget["timeout_seconds"],
                               memory_mib=budget["memory_mib"], reserve_mib=budget["reserve_mib"])
        finally:
            os.chdir(cwd)
    measured.update(snapshot_sha256=spec["snapshot_sha256"], source_inventory_sha256=snapshot.stem,
                    verified_source_files=len(prov["source_sha256"]),
                    native_extensions=prov["native_extensions"], admission_free_gpu_mib=free,
                    cpu_affinity=prov["cpu_affinity"])
    write(dest, measured)
    print(measured, flush=True)


if __name__ == "__main__":
    spec = read(f"{PREFIX}-specification.json")
    assert sha256(Path(__file__)) == spec["producer_sha256"]
    if sys.argv[1:] == []:
        launch(spec)
    else:
        assert sys.argv[1] == "--worker"
        worker(spec, Path(sys.argv[2]))
