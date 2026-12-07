"""Run the archived 4° map without prescribed diffusivity and with external surface work."""

import ast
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
PREFIX = "global-adjustment-native-diffusivity-v1"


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
    if result["status"] != "measured_native_diffusivity_candidate":
        raise SystemExit(1)


def variant(module, name, directory, source_hash, change, extra):
    original = ref(module.__file__)
    assert original["sha256"] == source_hash
    body = ast.parse(checked(original).read_text()).body
    function = next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == name)
    change(function.body)
    path = directory / f"{name}.py"
    tree = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    path.write_text(ast.unparse(tree) + "\n")
    namespace = {**vars(module), **extra}
    exec(compile(tree, str(path), "exec"), namespace)
    setattr(module, name, namespace[name])
    return dict(original=original, variant=ref(path))


def remove_prescribed_diffusivity(body):
    indices = [
        i
        for i, node in enumerate(body)
        if ast.unparse(node) == "vs.kappaH = npx.maximum(settings.kappaH_min, vs.kappaM / vs.Prandtlnumber)"
    ]
    assert len(indices) == 1
    i = indices[0]
    assert isinstance(body[i + 1], ast.If)
    assert ast.unparse(body[i + 1].test) == "settings.enable_kappaH_profile"
    body[i : i + 2] = ast.parse("vs.kappaH = vs.kappaM / vs.Prandtlnumber").body


def observe_tracer_inputs(body):
    i = next(i for i, node in enumerate(body) if ast.unparse(node) == "thickness = cell_thickness(state)[2:-2, 2:-2]")
    body[i + 1 : i + 1] = ast.parse("""
jax.debug.callback(record, dict(
    T=vs.temp[2:-2, 2:-2, :, vs.taup1], S=vs.salt[2:-2, 2:-2, :, vs.taup1],
    kappaH=vs.kappaH[2:-2, 2:-2], tracer_width=thickness, dzw=vs.dzw, zw=vs.zw,
    flux_T=vs.forc_temp_surface[2:-2, 2:-2], flux_S=vs.forc_salt_surface[2:-2, 2:-2]))
""").body


def external_surface_work(body):
    i = next(
        i for i, node in enumerate(body) if ast.unparse(node) == "forc = vs.K_diss_v - vs.P_diss_v - vs.P_diss_adv"
    )
    body[i : i + 1] = ast.parse("""
interior_work = update(vs.P_diss_v, at[..., -1], 0.0)
forc = vs.K_diss_v - interior_work - vs.P_diss_adv
""").body
    i = next(
        i
        for i, node in enumerate(body)
        if isinstance(node, ast.Assign)
        and ast.unparse(node.value).startswith("update(vs.tke, at[2:-2, 2:-2, :, vs.taup1], npx.where(water_mask, sol,")
    )
    body[i:i] = ast.parse("""
jax.debug.callback(record, dict(
    a=a_tri, b=b_tri, c=c_tri, b_edge=b_tri_edge, rhs=d_tri, sol=sol, water=water_mask, edge=edge_mask,
    P_diss_v=vs.P_diss_v[2:-2, 2:-2], P_diss_nonlin=vs.P_diss_nonlin[2:-2, 2:-2],
    P_diss_adv=vs.P_diss_adv[2:-2, 2:-2], K_diss_v=vs.K_diss_v[2:-2, 2:-2],
    K_diss_bot=vs.K_diss_bot[2:-2, 2:-2], eke_diss_iw=vs.eke_diss_iw[2:-2, 2:-2],
    eke_diss_tke=vs.eke_diss_tke[2:-2, 2:-2], forc_tke_surface=vs.forc_tke_surface[2:-2, 2:-2],
    occupied_width=interior_width, nominal_width=nominal_width[2:-2, 2:-2],
    input_tke=vs.tke[2:-2, 2:-2, :, vs.tau], kappaM=vs.kappaM[2:-2, 2:-2],
    mwave=vs.mxl[2:-2, 2:-2], sqrttke=vs.sqrttke[2:-2, 2:-2]))
""").body


def worker(spec, output):
    from benchmarks.ad_demos.baseline import configure
    from benchmarks.ad_demos.__main__ import write_result

    configure("cpu")
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros.core import thermodynamics, tke
    from veros.ocean_response import OceanMap

    parent = load(spec["preparation"])
    proof = parent["provenance"]
    assert jax.default_backend() == "cpu" and jax.__version__ == proof["versions"]["jax"]
    assert parent["config"]["spinup_steps"] == 0
    report = dict(
        status="running",
        ordinary_steps=0,
        AD_calls=0,
        specification=ref(ROOT / (PREFIX + "-specification.json")),
        producer=ref(__file__),
    )
    write_result(output, report)
    ocean = ResearchOcean({**parent["config"], "device": "cpu"}, CASES["geometry_equilibrium"])
    for name in (
        "dt_mom",
        "dt_tracer",
        "enable_partial_cells",
        "enable_idemix",
        "enable_eke",
        "rho_0",
        "kappaH_min",
        "enable_kappaH_profile",
        "enable_tke_positive_diffusion",
    ):
        assert getattr(ocean.sim.state.settings, name) == parent["model_settings"][name], name
    assert not ocean.sim.state.settings.enable_idemix
    _, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    model = OceanMap(ocean.prepared, parameters, ocean.observe, period_steps=1, phases=(), ram_checkpoints=4)
    retained = ROOT / PREFIX
    captures = {}

    def receive(label):
        def capture(data):
            assert label not in captures
            captures[label] = {name: np.array(values, copy=True) for name, values in data.items()}

        return capture

    report["variants"] = {
        name: variant(
            module, name, retained, proof["source_sha256"][source], change, dict(jax=jax, record=receive(label))
        )
        for module, name, source, change, label in (
            (tke, "set_tke_diffusivities_kernel", "veros/core/tke.py", remove_prescribed_diffusivity, "unused"),
            (thermodynamics, "vertmix_tempsalt", "veros/core/thermodynamics.py", observe_tracer_inputs, "tracer"),
            (tke, "integrate_tke_kernel", "veros/core/tke.py", external_surface_work, "tke"),
        )
    }
    with np.load(checked(parent["samples"][-1]["packed_state"]), allow_pickle=False) as archive:
        projected = project(parent, archive["state"], report)
        inputs = archive["inputs"]
    carry, _ = model.construct(projected, inputs)
    with np.load(checked(spec["phase_arrays"]), allow_pickle=False) as phase:
        for name in ("temp", "salt"):
            np.testing.assert_array_equal(np.asarray(getattr(carry.variables, name)), phase[f"constructed_{name}"])
        np.testing.assert_array_equal(np.asarray(carry.variables.tke), np.maximum(phase["constructed_tke"], 0))
        for name in ("area_t", "maskT", "maskW", "zt", "dzw"):
            np.testing.assert_array_equal(np.asarray(getattr(carry.variables, name)), phase[name])
    assert [int(getattr(carry.variables, name)) for name in ("time", "itt", "tau", "taum1", "taup1")] == [0, 3, 0, 1, 2]
    write_result(output, report)
    mapped = np.asarray(model.mapping(projected, inputs))
    report["ordinary_steps"] = 1
    jax.effects_barrier()
    assert set(captures) == {"tracer", "tke"} and np.isfinite(mapped).all()
    for label, fields in (*captures.items(), ("mapped", dict(value=mapped))):
        path = retained / f"{label}.npz"
        with path.open("xb") as archive:
            np.savez_compressed(archive, **fields)
        assert path.stat().st_size <= spec["budget"]["payload_bytes"], path
        report[label] = ref(path)
    report["status"] = "measured_native_diffusivity_candidate"
    write_result(output, report)


if __name__ == "__main__":
    spec = load(ref(ROOT / (PREFIX + "-specification.json")))
    checked(spec["producer"])
    checked(spec["projection_source"])
    if len(sys.argv) == 1:
        launch(spec)
    else:
        worker(spec, Path(sys.argv[1]))
