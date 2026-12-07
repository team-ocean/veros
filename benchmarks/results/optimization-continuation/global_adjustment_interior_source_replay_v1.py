"""Observe the archived TKE source terms on the surviving deficit columns."""

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZipFile

import numpy as np

from global_adjustment_tke_projection_v1 import project
from passage_prescribed_density_runtime_v1 import checked, ref


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
PREFIX = "global-adjustment-interior-source-replay-v1"


def load(source):
    return json.loads(checked(source).read_text())


def launch(spec):
    from benchmarks.ad_demos.baseline import guarded
    import psutil

    output = ROOT / (PREFIX + "-result.json")
    retained = ROOT / PREFIX
    assert not output.exists() and not output.with_suffix(".log").exists() and not retained.exists()
    proof = load(spec["preparation"])["provenance"]
    budget = spec["budget"]
    assert psutil.virtual_memory().available / 2**20 >= budget["memory_mib"] + budget["reserve_mib"]
    retained.mkdir()
    with tempfile.TemporaryDirectory(prefix="veros-interior-source-") as temporary:
        checkout = Path(temporary)
        with ZipFile(checked(spec["archived_source"])) as archive:
            for name, digest in proof["source_sha256"].items():
                path = checkout / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(name))
                checked(dict(path=str(path), sha256=digest))
        for name, digest in proof["native_extensions"].items():
            shutil.copyfile(checked(dict(path=str(REPO / name), sha256=digest)), checkout / name)
        manifest = Path("veros/setups/global_4deg/assets.json")
        assert json.loads((REPO / manifest).read_text()) == {
            key: {name: item[name] for name in ("url", "md5")} for key, item in proof["assets"].items()
        }
        shutil.copyfile(REPO / manifest, checkout / manifest)
        for item in proof["assets"].values():
            asset = checked(item)
            destination = checkout / "assets" / "global_4deg" / asset.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(asset, destination)
        os.environ.update(
            PYTHONPATH=str(checkout),
            VEROS_ASSET_DIR=str(checkout / "assets"),
            JAX_PLATFORMS="cpu",
            UCX_TLS="self",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            VEROS_USE_SPECIAL_TDMA="0",
            XLA_FLAGS="",
            JAX_ENABLE_COMPILATION_CACHE="false",
        )
        os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:6]))
        os.chdir(checkout)
        result = guarded(
            [sys.executable, str(Path(__file__)), str(output)],
            output,
            timeout=budget["timeout_seconds"],
            memory_mib=budget["memory_mib"],
            reserve_mib=budget["reserve_mib"],
        )
    print(result["status"], result["resource_budget"], flush=True)
    if result["status"] != "verified_cpu_source_observations":
        raise SystemExit(1)


def choose_pairs(spec, phase):
    support = load(spec["original_deficit_support"])
    remaining = load(spec["boundary_rerouting_bound"])
    certified = {tuple(index) for index in support["certified_owned_horizontal_indices"]}
    wet = phase["maskW"][2:-2, 2:-2]
    tke = phase["constructed_tke"][2:-2, 2:-2, :, 0]
    has_tke = np.any(wet & (tke > 0), axis=-1)
    pairs = []
    for row in remaining["still_certified"]:
        if not row["zero_incoming_tke"]:
            continue
        x, y = row["owned_index"]
        assert (x, y) in certified and not has_tke[x, y]
        eligible = np.argwhere(has_tke & np.all(wet == wet[x, y], axis=-1))
        distances = []
        for i, j in eligible:
            if (i, j) not in certified:
                dx = min(abs(i - x), wet.shape[0] - abs(i - x))
                distances.append((dx * dx + (j - y) ** 2, int(i), int(j)))
        squared_distance, i, j = min(distances)
        pairs.append(
            dict(deficit=[x, y], positive_stock_control=[i, j], wrapped_squared_index_distance=int(squared_distance))
        )
    assert len(pairs) == 7
    return pairs


def compare_observations(spec, measured, archived, columns):
    errors = {}
    for key in archived.files:
        if key in ("tau", "iteration", "dzt"):
            np.testing.assert_array_equal(measured[key], archived[key])
            continue
        sample = measured[key][:2]
        expected = archived[key]
        if key in ("edge", "water"):
            np.testing.assert_array_equal(sample, expected)
            continue
        mask = archived["water"][..., -1] if sample.ndim == 1 else archived["water"]
        sample, expected = sample[mask], expected[mask]
        np.testing.assert_allclose(
            sample, expected, rtol=spec["cpu_gpu_column_rtol"], atol=spec["cpu_gpu_column_atol"], err_msg=key
        )
        errors[key] = float(np.max(np.abs(sample - expected)))
    assert len(measured["water"]) == len(columns)
    return errors


def worker(spec, output):
    from benchmarks.ad_demos.baseline import configure
    from benchmarks.ad_demos.__main__ import write_result

    configure("cpu")
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros.ocean_response import OceanMap
    from global_adjustment_tke_column_v1 import install_observer

    report = dict(
        status="running",
        ordinary_steps=0,
        AD_calls=0,
        specification=ref(ROOT / (PREFIX + "-specification.json")),
        producer=ref(__file__),
    )
    write_result(output, report)
    parent = load(spec["preparation"])
    proof = parent["provenance"]
    assert jax.default_backend() == "cpu" and jax.__version__ == proof["versions"]["jax"]
    assert parent["config"]["spinup_steps"] == 0
    old_obs = load(load(spec["projected_replay"])["report"])
    with np.load(checked(spec["phase_arrays"]), allow_pickle=False) as phase:
        pairs = choose_pairs(spec, phase)
        source = phase["constructed_tke"].copy()
    columns = list(
        dict.fromkeys(
            [tuple(index) for index in old_obs["columns"]]
            + [tuple(pair[label]) for pair in pairs for label in ("deficit", "positive_stock_control")]
        )
    )
    retained = ROOT / PREFIX
    captures = []

    def observe(data):
        assert not captures
        captures.append({name: np.array(values, copy=True) for name, values in data.items()})

    ocean = ResearchOcean({**parent["config"], "device": "cpu"}, CASES["geometry_equilibrium"])
    for name in ("dt_mom", "dt_tracer", "enable_partial_cells", "enable_idemix", "enable_eke", "rho_0"):
        assert getattr(ocean.sim.state.settings, name) == parent["model_settings"][name], name
    _, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    model = OceanMap(ocean.prepared, parameters, ocean.observe, period_steps=1, phases=(), ram_checkpoints=4)
    report["observer"] = install_observer(spec, retained, proof["source_sha256"]["veros/core/tke.py"], columns, observe)
    report.update(columns=columns, pairs=pairs)
    with np.load(checked(parent["samples"][-1]["packed_state"]), allow_pickle=False) as archive:
        projected = project(parent, archive["state"], report)
        inputs = archive["inputs"]
    carry, _ = model.construct(projected, inputs)
    np.testing.assert_array_equal(np.asarray(carry.variables.tke), np.maximum(source, 0))
    assert [int(getattr(carry.variables, name)) for name in ("time", "itt", "tau", "taum1", "taup1")] == [0, 3, 0, 1, 2]
    write_result(output, report)

    mapped = np.asarray(model.mapping(projected, inputs))
    report["ordinary_steps"] = 1
    jax.effects_barrier()
    assert len(captures) == 1
    measured = captures[0]
    payload = retained / "implicit-columns.npz"
    with payload.open("xb") as archive:
        np.savez_compressed(archive, **measured)
    assert payload.stat().st_size <= spec["budget"]["payload_bytes"]
    report["payload"] = ref(payload)
    write_result(output, report)
    with np.load(checked(old_obs["payload"]), allow_pickle=False) as archive:
        report["cpu_gpu_column_absolute_errors"] = compare_observations(spec, measured, archive, columns)
    with np.load(checked(old_obs["projected_map"]), allow_pickle=False) as archived_map:
        expected = archived_map["value"]
    assert np.isfinite(mapped).all()
    frame_error = float(np.max(np.abs(mapped - expected)))
    assert frame_error <= spec["cpu_gpu_packed_absolute_tolerance"], frame_error
    report.update(status="verified_cpu_source_observations", scaled_cpu_gpu_map_maximum_difference=frame_error)
    write_result(output, report)


if __name__ == "__main__":
    spec = load(ref(ROOT / (PREFIX + "-specification.json")))
    checked(spec["producer"])
    checked(spec["observer_source"])
    checked(spec["projection_source"])
    if len(sys.argv) == 1:
        launch(spec)
    else:
        worker(spec, Path(sys.argv[1]))
