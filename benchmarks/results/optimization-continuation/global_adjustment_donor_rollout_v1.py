"""Compare post-solve donor-cell transport on the archived 4° failure path."""

import ast
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from global_adjustment_donor_transport_v1 import oracle, post_solve_donor
from global_adjustment_euler_inventory_v2 import inventory
from global_adjustment_euler_rollout_v1 import euler_tke
from global_adjustment_native_diffusivity_v1 import (
    REPO,
    ROOT,
    load,
    observe_tracer_inputs,
    remove_prescribed_diffusivity,
    variant,
)
from global_adjustment_tke_projection_v1 import project
from passage_prescribed_density_runtime_v1 import checked, ref

PREFIX = "global-adjustment-donor-rollout-v1"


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
    with tempfile.TemporaryDirectory(prefix="veros-tke-donor-") as temporary:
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
    if result["status"] not in ("completed_bounded_donor_rollout", "observed_donor_rollout_failure"):
        raise SystemExit(1)


def donor_tke(body):
    euler_tke(body)
    i = next(
        i
        for i, node in enumerate(body)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "settings.enable_tke_superbee_advection"
    )
    body[i:i] = ast.parse("pretransport = vs.tke[..., vs.taup1]").body
    i = next(i for i, node in enumerate(body) if isinstance(node, ast.Return))
    body[i:i] = ast.parse("""
donor, metrics = post_solve_donor(state, pretransport, interior_width, substeps)
old_euler = vs.tke[..., vs.taup1]
# Preserve the known first step to expose the identical second-step failure state.
use_old = vs.itt == 3
result = npx.where(use_old, old_euler, donor)
owned = (slice(2, -2), slice(2, -2))
new_tendency = (donor[owned] - pretransport[owned]) / settings.dt_tracer
vs.dtke = update(vs.dtke, at[2:-2, 2:-2, :, vs.tau], npx.where(use_old, vs.dtke[owned][..., vs.tau], new_tendency))
conditional_outputs.update(dtke=vs.dtke)
vs.tke = update(vs.tke, at[..., vs.taup1], result)
jax.debug.callback(record_transport, dict(**metrics, old_euler=old_euler[owned], donor=donor[owned]))
""").body


def match_saved_step(saved, current, old_euler, wet):
    with np.load(checked(saved["arrays"]), allow_pickle=False) as baseline:
        np.testing.assert_array_equal(wet, baseline["water"])
        for field in ("input_tke", "rhs", "sol"):
            np.testing.assert_allclose(current[field][wet], baseline[field][wet], rtol=2e-13, atol=1e-15)
        np.testing.assert_allclose(old_euler[wet], baseline["final"][wet], rtol=2e-13, atol=1e-15)
        return float(np.max(np.abs(old_euler[wet] - baseline["final"][wet])))


def worker(spec, output):
    from benchmarks.ad_demos.__main__ import write_result
    from benchmarks.ad_demos.baseline import configure

    configure("cpu")
    import jax
    import jax.numpy as jnp

    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros import runtime_settings
    from veros.core import thermodynamics, tke
    from veros.ocean_response import OceanMap

    parent = load(spec["preparation"])
    proof = parent["provenance"]
    settings = parent["model_settings"]
    assert jax.default_backend() == "cpu" and jax.__version__ == proof["versions"]["jax"]
    assert parent["config"]["spinup_steps"] == 0
    assert not runtime_settings.pyom_compatibility_mode
    old = load(spec["euler_rollout"])
    assert old["status"] == "observed_euler_rollout_failure" and old["ordinary_steps"] == 2
    substeps = spec["transport_substeps"]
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

    instrumentation = dict(
        jax=jax, record_transport=receive("transport"), post_solve_donor=post_solve_donor, substeps=substeps
    )
    report["variants"] = {
        name: variant(
            module, name, retained, proof["source_sha256"][source], change, dict(instrumentation, record=receive(label))
        )
        for module, name, source, change, label in (
            (tke, "set_tke_diffusivities_kernel", "veros/core/tke.py", remove_prescribed_diffusivity, "unused"),
            (thermodynamics, "vertmix_tempsalt", "veros/core/thermodynamics.py", observe_tracer_inputs, "tracer"),
            (tke, "integrate_tke_kernel", "veros/core/tke.py", donor_tke, "tke"),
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
        assert set(captures) == {"tke", "tracer", "transport"}
        tke_stage = captures.pop("tke")
        tracer_stage = captures.pop("tracer")
        transport = captures.pop("transport")
        vs = carry.variables
        assert float(vs.time) == step * dt and int(vs.itt) == 3 + step
        wet = tke_stage["water"]
        raw = tke_stage["sol"]
        current = int(vs.tau)
        final = np.asarray(vs.tke)[2:-2, 2:-2, :, current]
        eke = np.asarray(vs.eke)[2:-2, 2:-2, :, current]
        surface_clamped = raw.copy()
        surface_clamped[..., -1] = np.maximum(0, raw[..., -1])
        volume = np.where(wet, area[..., None] * tke_stage["occupied_width"], 0)
        donor = transport["donor"]
        old_euler = transport["old_euler"]
        expected, max_unit_delta, cfl = oracle(transport, surface_clamped, volume, dt, substeps)
        stage = dict(
            step=step,
            time_seconds=float(vs.time),
            applied="legacy_euler" if step == 1 else "post_solve_donor",
            raw_minimum_m2_s2=float(raw[wet].min()),
            final_minimum_m2_s2=float(final[wet].min()),
            eke_minimum_m2_s2=float(eke[wet].min()),
            raw_negative_levels=int(np.count_nonzero(wet & (raw < -margin))),
            final_negative_levels=int(np.count_nonzero(wet & (final < -margin))),
            eke_negative_levels=int(np.count_nonzero(wet & (eke < -margin))),
            old_euler_negative_levels=int(np.count_nonzero(wet & (old_euler < -margin))),
            maximum_active_diffusivity_m2_s=float(tracer_stage["kappaH"][wet].max()),
            maximum_full_step_volume_imbalance_fraction=max_unit_delta,
            maximum_substep_outgoing_fraction=cfl,
        )
        if step <= len(old["steps"]):
            stage["maximum_difference_from_matched_euler_m2_s2"] = match_saved_step(
                old["steps"][step - 1], tke_stage, old_euler, wet
            )
        path = retained / f"step-{step}.npz"
        with path.open("xb") as archive:
            np.savez_compressed(
                archive, **tke_stage, **transport, kappaH=tracer_stage["kappaH"], final=final, eke=eke, volume=volume
            )
        assert path.stat().st_size <= spec["budget"]["step_payload_bytes"]
        stage["arrays"] = ref(path)
        report["steps"].append(stage)
        write_result(output, report)
        if cfl > 1:
            report["status"] = "observed_donor_rollout_failure"
            break
        assert all(np.isfinite(field[wet]).all() for field in (raw, final, donor, eke))
        np.testing.assert_allclose(donor[wet], expected[wet], rtol=2e-13, atol=1e-15)
        np.testing.assert_array_equal(final[wet], (old_euler if step == 1 else donor)[wet])
        stock = float(np.sum(rho * volume * (np.abs(donor) + np.abs(surface_clamped)), dtype=np.longdouble))
        budget = inventory(donor - surface_clamped, volume, rho, stock, spec["roundoff_ulps"])
        stage["donor_inventory"] = budget
        stage["donor_minimum_m2_s2"] = float(donor[wet].min())
        stage["donor_oracle_maximum_error_m2_s2"] = float(np.max(np.abs((donor - expected)[wet])))
        if step == 2:
            target = tuple(spec["failure_owned_index"])
            assert old_euler[target] < -margin
            stage["matched_witness"] = dict(
                owned_index=list(target), old_euler_m2_s2=float(old_euler[target]), donor_m2_s2=float(donor[target])
            )
        if (
            stage["raw_negative_levels"]
            or stage["final_negative_levels"]
            or stage["eke_negative_levels"]
            or stage["donor_minimum_m2_s2"] < -margin
            or not budget["passes"]
        ):
            report["status"] = "observed_donor_rollout_failure"
            break
    else:
        report["status"] = "completed_bounded_donor_rollout"
    write_result(output, report)


if __name__ == "__main__":
    spec = load(ref(ROOT / (PREFIX + "-specification.json")))
    for key in (
        "producer",
        "transport_producer",
        "euler_producer",
        "one_step_producer",
        "projection_source",
        "inventory_producer",
        "eke_precedent_patch",
    ):
        checked(spec[key])
    if len(sys.argv) == 1:
        launch(spec)
    else:
        worker(spec, Path(sys.argv[1]))
