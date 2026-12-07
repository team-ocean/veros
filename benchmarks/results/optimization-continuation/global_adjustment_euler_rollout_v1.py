"""Advance the archived 4° state with the current Superbee tendency only."""

import ast
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from global_adjustment_euler_inventory_v2 import inventory
from global_adjustment_finite_tracer_budget_v2 import unpack
from global_adjustment_native_diffusivity_v1 import (
    REPO,
    ROOT,
    external_surface_work,
    load,
    observe_tracer_inputs,
    remove_prescribed_diffusivity,
    variant,
)
from global_adjustment_tke_projection_v1 import project
from passage_prescribed_density_runtime_v1 import checked, ref

PREFIX = "global-adjustment-euler-rollout-v1"


def launch(spec):
    import psutil

    from benchmarks.ad_demos.baseline import guarded

    output = ROOT / (PREFIX + "-result.json")
    retained = ROOT / PREFIX
    assert not output.exists() and not output.with_suffix(".log").exists() and not retained.exists()
    proof = load(spec["preparation"])["provenance"]
    budget = spec["budget"]
    assert psutil.virtual_memory().available / 2**20 >= budget["memory_mib"] + budget["reserve_mib"]
    retained.mkdir()
    with tempfile.TemporaryDirectory(prefix="veros-tke-euler-") as temporary:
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
            source = checked(item)
            destination = checkout / "assets" / "global_4deg" / source.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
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
            [sys.executable, __file__, str(output)],
            output,
            timeout=budget["timeout_seconds"],
            memory_mib=budget["memory_mib"],
            reserve_mib=budget["reserve_mib"],
        )
    print(result["status"], result["resource_budget"], flush=True)
    if result["status"] not in ("completed_bounded_euler_rollout", "observed_euler_rollout_failure"):
        raise SystemExit(1)


def euler_tke(body):
    external_surface_work(body)
    expression = (
        "settings.dt_tracer * ((1.5 + settings.AB_eps) * vs.dtke[:, :, :, vs.tau] "
        "- (0.5 + settings.AB_eps) * vs.dtke[:, :, :, vs.taum1])"
    )
    matches = [node for statement in body for node in ast.walk(statement) if ast.unparse(node) == expression]
    assert len(matches) == 1 and isinstance(matches[0], ast.BinOp)
    matches[0].right = ast.parse("vs.dtke[:, :, :, vs.tau]", mode="eval").body


def check_first_step(spec, captured, tendency, endpoint, settings):
    baseline = load(spec["one_step_candidate"])
    prep = load(spec["preparation"])
    layout_item = next(
        item for item in prep["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json"
    )
    shape = tuple(settings[key] for key in ("nx", "ny", "nz"))
    with np.load(checked(baseline["mapped"]), allow_pickle=False) as packed:
        saved = unpack(packed["value"], load(layout_item)["fields"], shape)
    wet = captured["water"]
    with np.load(checked(baseline["tke"]), allow_pickle=False) as prior:
        np.testing.assert_array_equal(prior["water"], wet)
        np.testing.assert_allclose(captured["rhs"][wet], prior["rhs"][wet], rtol=2e-13, atol=1e-15)
        np.testing.assert_allclose(captured["sol"][wet], prior["sol"][wet], rtol=2e-13, atol=1e-15)
        expected = prior["sol"].copy()
    old_tendency = saved["dtke"][..., 1]
    expected[..., -1] = np.maximum(0, expected[..., -1])
    expected += settings["dt_tracer"] * old_tendency
    np.testing.assert_allclose(tendency[wet], old_tendency[wet], rtol=2e-13, atol=1e-20)
    np.testing.assert_allclose(endpoint[wet], expected[wet], rtol=2e-13, atol=1e-15)
    return float(np.max(np.abs((endpoint - expected)[wet])))


def worker(spec, output):
    from benchmarks.ad_demos.__main__ import write_result
    from benchmarks.ad_demos.baseline import configure

    configure("cpu")
    import jax
    import jax.numpy as jnp

    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros.core import thermodynamics, tke
    from veros.ocean_response import OceanMap

    parent = load(spec["preparation"])
    proof = parent["provenance"]
    settings = parent["model_settings"]
    assert jax.default_backend() == "cpu" and jax.__version__ == proof["versions"]["jax"]
    assert parent["config"]["spinup_steps"] == 0
    report = dict(
        status="running",
        ordinary_steps=0,
        AD_calls=0,
        steps=[],
        specification=ref(ROOT / (PREFIX + "-specification.json")),
        producer=ref(__file__),
        clocks_seconds=dict(tracer=settings["dt_tracer"], momentum=settings["dt_mom"]),
    )
    write_result(output, report)
    ocean = ResearchOcean({**parent["config"], "device": "cpu"}, CASES["geometry_equilibrium"])
    for key in (
        "dt_mom",
        "dt_tracer",
        "enable_partial_cells",
        "enable_idemix",
        "enable_eke",
        "rho_0",
        "enable_tke_superbee_advection",
        "enable_tke_upwind_advection",
        "enable_tke_hor_diffusion",
    ):
        assert getattr(ocean.sim.state.settings, key) == settings[key], key
    assert settings["enable_tke_superbee_advection"] and not settings["enable_tke_upwind_advection"]
    assert not settings["enable_tke_hor_diffusion"]
    _, controls = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    model = OceanMap(ocean.prepared, controls, ocean.observe, period_steps=1, phases=(), ram_checkpoints=4)
    retained = ROOT / PREFIX
    captures = {}

    def receive(label):
        def capture(data):
            assert label not in captures
            captures[label] = {key: np.array(value, copy=True) for key, value in data.items()}

        return capture

    report["variants"] = {
        name: variant(
            module, name, retained, proof["source_sha256"][source], change, dict(jax=jax, record=receive(label))
        )
        for module, name, source, change, label in (
            (tke, "set_tke_diffusivities_kernel", "veros/core/tke.py", remove_prescribed_diffusivity, "unused"),
            (thermodynamics, "vertmix_tempsalt", "veros/core/thermodynamics.py", observe_tracer_inputs, "tracer"),
            (tke, "integrate_tke_kernel", "veros/core/tke.py", euler_tke, "tke"),
        )
    }
    with np.load(checked(parent["samples"][-1]["packed_state"]), allow_pickle=False) as archive:
        projected = project(parent, archive["state"], report)
        inputs = archive["inputs"]
    carry, parameters = model.construct(projected, inputs)
    variables = carry.variables
    assert [int(getattr(variables, name)) for name in ("time", "itt", "tau", "taum1", "taup1")] == [0, 3, 0, 1, 2]
    with np.load(checked(spec["phase_arrays"]), allow_pickle=False) as phase:
        for name in ("temp", "salt", "tke"):
            field = phase[f"constructed_{name}"]
            expected = np.maximum(field, 0) if name == "tke" else field
            np.testing.assert_array_equal(np.asarray(getattr(variables, name)), expected)
        for name in ("area_t", "maskT", "maskW", "zt", "dzw"):
            np.testing.assert_array_equal(np.asarray(getattr(variables, name)), phase[name])
    area = np.asarray(variables.area_t)[2:-2, 2:-2]
    dt = settings["dt_tracer"]
    rho = settings["rho_0"]
    margin = spec["sign_margin_m2_s2"]
    for step in range(1, spec["budget"]["ordinary_steps"] + 1):
        carry = model.advance(carry, parameters, 1)
        report["ordinary_steps"] = step
        write_result(output, report)
        jax.effects_barrier()
        assert set(captures) == {"tke", "tracer"}
        tke_stage = captures.pop("tke")
        tracer_stage = captures.pop("tracer")
        vs = carry.variables
        assert float(vs.time) == step * dt and int(vs.itt) == 3 + step
        current, previous = int(vs.tau), int(vs.taum1)
        wet = tke_stage["water"]
        raw = tke_stage["sol"]
        final = np.asarray(vs.tke)[2:-2, 2:-2, :, current]
        tendency = np.asarray(vs.dtke)[2:-2, 2:-2, :, previous]
        eke = np.asarray(vs.eke)[2:-2, 2:-2, :, current]
        surface_clamped = raw.copy()
        surface_clamped[..., -1] = np.maximum(0, raw[..., -1])
        np.testing.assert_allclose(final[wet], (surface_clamped + dt * tendency)[wet], rtol=2e-13, atol=1e-15)
        volume = np.where(wet, area[..., None] * tke_stage["occupied_width"], 0)
        assert np.isfinite(raw[wet]).all() and np.isfinite(final[wet]).all() and np.isfinite(eke[wet]).all()
        moved = float(np.sum(rho * volume * np.abs(dt * tendency), dtype=np.longdouble))
        stock = float(np.sum(rho * volume * (np.abs(final) + np.abs(surface_clamped)), dtype=np.longdouble))
        flux_budget = inventory(dt * tendency, volume, rho, moved, spec["roundoff_ulps"])
        stock_budget = inventory(final - surface_clamped, volume, rho, stock, spec["roundoff_ulps"])
        stage = dict(
            step=step,
            time_seconds=float(vs.time),
            raw_minimum_m2_s2=float(raw[wet].min()),
            final_minimum_m2_s2=float(final[wet].min()),
            eke_minimum_m2_s2=float(eke[wet].min()),
            raw_negative_levels=int(np.count_nonzero(wet & (raw < -margin))),
            final_negative_levels=int(np.count_nonzero(wet & (final < -margin))),
            eke_negative_levels=int(np.count_nonzero(wet & (eke < -margin))),
            maximum_active_diffusivity_m2_s=float(tracer_stage["kappaH"][wet].max()),
            flux_inventory=flux_budget,
            endpoint_inventory=stock_budget,
        )
        if step == 1:
            stage["maximum_difference_from_saved_euler_m2_s2"] = check_first_step(
                spec, tke_stage, tendency, final, settings
            )
        path = retained / f"step-{step}.npz"
        with path.open("xb") as archive:
            np.savez_compressed(
                archive, **tke_stage, kappaH=tracer_stage["kappaH"], tendency=tendency, final=final, eke=eke
            )
        assert path.stat().st_size <= spec["budget"]["step_payload_bytes"]
        stage["arrays"] = ref(path)
        report["steps"].append(stage)
        write_result(output, report)
        if (
            stage["raw_negative_levels"]
            or stage["final_negative_levels"]
            or not (flux_budget["passes"] and stock_budget["passes"])
        ):
            report["status"] = "observed_euler_rollout_failure"
            break
    else:
        report["status"] = "completed_bounded_euler_rollout"
    write_result(output, report)


if __name__ == "__main__":
    spec = load(ref(ROOT / (PREFIX + "-specification.json")))
    for key in ("producer", "one_step_producer", "projection_source", "inventory_producer", "unpack_producer"):
        checked(spec[key])
    if len(sys.argv) == 1:
        launch(spec)
    else:
        worker(spec, Path(sys.argv[1]))
