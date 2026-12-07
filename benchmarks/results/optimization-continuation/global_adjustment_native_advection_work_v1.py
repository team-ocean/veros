"""Replay bounded tracer-advection work allocation on the archived 4° failure."""

import ast
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from global_adjustment_advection_work_v1 import work_allocation
from global_adjustment_donor_transport_v1 import oracle, post_solve_donor
from global_adjustment_euler_inventory_v2 import inventory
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

PREFIX = "global-adjustment-native-advection-work-v1"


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
    with tempfile.TemporaryDirectory(prefix="veros-bounded-advection-work-") as temporary:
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
    if result["status"] not in ("completed_advection_work_rollout", "observed_advection_work_failure"):
        raise SystemExit(1)


def donor_tke(body):
    external_surface_work(body)
    start = next(
        i
        for i, node in enumerate(body)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "settings.enable_tke_superbee_advection"
    )
    end = next(i for i, node in enumerate(body) if isinstance(node, ast.Return))
    assert "Adam Bashforth time stepping" in ast.unparse(body[end - 1])
    body[start:end] = ast.parse("""
pretransport = vs.tke[..., vs.taup1]
donor, metrics = post_solve_donor(state, pretransport, interior_width, substeps)
owned = (slice(2, -2), slice(2, -2))
tendency = (donor[owned] - pretransport[owned]) / settings.dt_tracer
vs.dtke = update(vs.dtke, at[2:-2, 2:-2, :, vs.tau], tendency)
conditional_outputs.update(dtke=vs.dtke)
vs.tke = update(vs.tke, at[..., vs.taup1], donor)
jax.debug.callback(record_transport, metrics)
""").body


def bounded_advection_work(body):
    conservation = next(
        node
        for node in body
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "settings.enable_conserve_energy and settings.enable_tke"
    )
    index = next(
        i
        for i, node in enumerate(conservation.body)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "settings.enable_tke_positive_diffusion"
    )
    existing = conservation.body[index]
    assert "redistribute(global_sum(fxa), available, volume, settings.dt_mom)" in ast.unparse(existing)
    conservation.body[index : index + 1] = (
        existing.body + ast.parse("jax.debug.callback(record, dict(global_power=global_sum(fxa)))").body
    )


def verify_work(tke_stage, advection, volume, settings):
    wet = tke_stage["water"]
    width = tke_stage["occupied_width"]
    nominal = tke_stage["nominal_width"]
    dt = settings["dt_mom"]
    rho = settings["rho_0"]
    power = float(advection["global_power"])
    work_volume = volume * nominal / width
    actual = tke_stage["P_diss_adv"]
    actual_total = np.sum(actual * work_volume, dtype=np.longdouble)
    tolerance = 64 * np.finfo(float).eps * abs(power)
    assert abs(actual_total - power) <= tolerance
    if power:
        allocated, _ = work_allocation(abs(power), tke_stage["input_tke"] * width / nominal, work_volume, dt)
        allocated *= np.sign(power)
    else:
        allocated = np.zeros_like(work_volume)
    np.testing.assert_allclose(actual[wet], allocated[wet], rtol=2e-13, atol=1e-22)
    wet_interior = wet[..., :-1]
    debit = (dt * actual * nominal / width)[..., :-1]
    assert np.all(debit[wet_interior] <= tke_stage["input_tke"][..., :-1][wet_interior])
    surface_work = np.sum((actual * work_volume)[..., -1], dtype=np.longdouble)
    return dict(
        global_signed_power_w=rho * power,
        surface_signed_power_w=float(rho * surface_work),
        surface_fraction=float(surface_work / power) if power else 0,
        global_power_defect_w=float(rho * (actual_total - power)),
        maximum_allocation_error_m2_s3=float(np.max(np.abs(actual[wet] - allocated[wet]))),
        minimum_surface_raw_tke_m2_s2=float(tke_stage["sol"][..., -1][wet[..., -1]].min()),
    )


def first_step_reference(prior, frozen, tke_stage, budget, settings):
    wet = tke_stage["water"]
    with np.load(checked(prior["arrays"]), allow_pickle=False) as baseline:
        np.testing.assert_array_equal(wet, baseline["water"])
        for field in (
            "input_tke",
            "a",
            "b",
            "b_edge",
            "c",
            "P_diss_v",
            "P_diss_nonlin",
            "K_diss_v",
            "K_diss_bot",
            "eke_diss_iw",
            "eke_diss_tke",
            "forc_tke_surface",
        ):
            np.testing.assert_allclose(tke_stage[field], baseline[field], rtol=2e-13, atol=1e-15, err_msg=field)
        delta = baseline["P_diss_adv"] - tke_stage["P_diss_adv"]
        expected = (
            baseline["rhs"] + settings["dt_mom"] * delta * tke_stage["nominal_width"] / tke_stage["occupied_width"]
        )
        np.testing.assert_allclose(tke_stage["rhs"][wet], expected[wet], rtol=2e-13, atol=1e-15)
    prediction = frozen["allocation_outcomes"]["bounded_allocation"]
    np.testing.assert_allclose(budget["global_signed_power_w"], frozen["signed_work_power_w"], rtol=2e-13)
    np.testing.assert_allclose(budget["surface_fraction"], frozen["bounded_surface_fraction"], rtol=2e-13)
    np.testing.assert_allclose(
        budget["minimum_surface_raw_tke_m2_s2"], prediction["minimum_surface_raw_tke_m2_s2"], rtol=2e-13, atol=1e-15
    )
    np.testing.assert_allclose(tke_stage["sol"][wet].min(), prediction["minimum_raw_tke_m2_s2"], rtol=2e-13, atol=1e-15)
    return float(np.max(np.abs(tke_stage["rhs"][wet] - expected[wet])))


def measure_lane(spec, output, report, lane, model, prior, captures, settings, archive_reference, phase_inputs):
    import jax

    from benchmarks.ad_demos.__main__ import write_result

    frozen = load(spec["allocation_prediction"])
    label = lane["label"]
    entry = dict(label=label, iteration=lane["iteration"], original_root_residual=lane["residual"], steps=[])
    report["lanes"].append(entry)
    prep = load(spec["preparation"])
    with np.load(checked(archive_reference), allow_pickle=False) as archive:
        projected = project(prep, archive["state"], entry)
        inputs = archive["inputs"]
    np.testing.assert_array_equal(inputs, phase_inputs)
    carry, parameters = model.construct(projected, inputs)
    variables = carry.variables
    assert [int(getattr(variables, name)) for name in ("time", "itt", "tau", "taum1", "taup1")] == [0, 3, 0, 1, 2]
    with np.load(checked(spec["phase_arrays"]), allow_pickle=False) as phase:
        for name in ("area_t", "maskT", "maskW", "zt", "dzw"):
            np.testing.assert_array_equal(np.asarray(getattr(variables, name)), phase[name])
    area = np.asarray(variables.area_t)[2:-2, 2:-2]
    wet = np.asarray(variables.maskW)[2:-2, 2:-2]
    incoming = np.asarray(variables.tke)[2:-2, 2:-2, :, 0]
    assert np.all(incoming[wet] >= 0)
    entry["incoming_zero_tke_columns"] = int(np.count_nonzero(wet[..., -1] & ~np.any(wet & (incoming > 0), axis=-1)))
    entry["incoming_positive_tke_levels"] = int(np.count_nonzero(wet & (incoming > 0)))
    dt, rho = settings["dt_tracer"], settings["rho_0"]
    margin, substeps = spec["sign_margin_m2_s2"], spec["transport_substeps"]
    for step in range(1, lane["maximum_steps"] + 1):
        carry = model.advance(carry, parameters, 1)
        report["ordinary_steps"] += 1
        write_result(output, report)
        jax.effects_barrier()
        assert set(captures) == {"tke", "tracer", "transport", "advection"}
        tke_stage, tracer_stage, transport = (captures.pop(name) for name in ("tke", "tracer", "transport"))
        advection = captures.pop("advection")
        vs = carry.variables
        assert float(vs.time) == step * dt and int(vs.itt) == 3 + step
        np.testing.assert_array_equal(wet, tke_stage["water"])
        raw = tke_stage["sol"]
        np.testing.assert_array_equal(incoming[wet], tke_stage["input_tke"][wet])
        current = int(vs.tau)
        final = np.asarray(vs.tke)[2:-2, 2:-2, :, current]
        eke = np.asarray(vs.eke)[2:-2, 2:-2, :, current]
        surface_clamped = raw.copy()
        surface_clamped[..., -1] = np.maximum(0, raw[..., -1])
        volume = np.where(wet, area[..., None] * tke_stage["occupied_width"], 0)
        expected, max_unit_delta, cfl = oracle(transport, surface_clamped, volume, dt, substeps)
        row = dict(
            step=step,
            time_seconds=float(vs.time),
            raw_minimum_m2_s2=float(raw[wet].min()),
            final_minimum_m2_s2=float(final[wet].min()),
            eke_minimum_m2_s2=float(eke[wet].min()),
            raw_negative_levels=int(np.count_nonzero(wet & (raw < -margin))),
            final_negative_levels=int(np.count_nonzero(wet & (final < -margin))),
            eke_negative_levels=int(np.count_nonzero(wet & (eke < -margin))),
            transport_only_negative_levels=int(np.count_nonzero(wet & (raw >= -margin) & (final < -margin))),
            maximum_active_diffusivity_m2_s=float(tracer_stage["kappaH"][wet].max()),
            maximum_full_step_volume_imbalance_fraction=max_unit_delta,
            maximum_substep_outgoing_fraction=cfl,
        )
        path = ROOT / PREFIX / f"{label}-step-{step}.npz"
        with path.open("xb") as archive:
            np.savez_compressed(
                archive,
                **tke_stage,
                **transport,
                **advection,
                kappaH=tracer_stage["kappaH"],
                final=final,
                eke=eke,
                volume=volume,
            )
        assert path.stat().st_size <= spec["budget"]["step_payload_bytes"]
        row["arrays"] = ref(path)
        entry["steps"].append(row)
        write_result(output, report)
        if cfl > 1:
            entry["failure_gate"] = "transport_cfl"
            return False
        assert all(np.isfinite(field[wet]).all() for field in (raw, final, eke))
        np.testing.assert_allclose(final[wet], expected[wet], rtol=2e-13, atol=1e-15)
        rho_volume = rho * volume
        stock = float(np.sum(rho_volume * (np.abs(final) + np.abs(surface_clamped)), dtype=np.longdouble))
        row["transport_inventory"] = inventory(final - surface_clamped, volume, rho, stock, spec["roundoff_ulps"])
        row["transport_oracle_maximum_error_m2_s2"] = float(np.max(np.abs((final - expected)[wet])))
        row["work_budget"] = verify_work(tke_stage, advection, volume, settings)
        row["maximum_surface_tke_correction_m3_s3"] = float(np.max(np.asarray(vs.tke_surf_corr)[2:-2, 2:-2]))
        if step == 1:
            row["matched_rhs_difference_m2_s2"] = first_step_reference(
                prior, frozen, tke_stage, row["work_budget"], settings
            )
        if row["maximum_surface_tke_correction_m3_s3"] > 0:
            entry["failure_gate"] = "surface_tke_floor"
            return False
        if row["raw_negative_levels"]:
            entry["failure_gate"] = "implicit_tke_source"
            return False
        if row["final_negative_levels"] or not row["transport_inventory"]["passes"]:
            entry["failure_gate"] = "tke_transport"
            return False
        if row["eke_negative_levels"]:
            entry["failure_gate"] = "eke_positivity"
            return False
        incoming = final
    return True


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
    prior = load(spec["admitted_rollout"])
    assert prior["lanes"][1]["failure_gate"] == "implicit_tke_source"
    substeps = spec["transport_substeps"]
    report = dict(
        status="running",
        ordinary_steps=0,
        AD_calls=0,
        lanes=[],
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
            (
                thermodynamics,
                "advect_temp_salt_enthalpy",
                "veros/core/thermodynamics.py",
                bounded_advection_work,
                "advection",
            ),
            (tke, "integrate_tke_kernel", "veros/core/tke.py", donor_tke, "tke"),
        )
    }
    by_iteration = {sample["iteration"]: sample for sample in parent["samples"]}
    lanes = spec["lanes"]
    reference = by_iteration[spec["reference_iteration"]]["packed_state"]
    with np.load(checked(reference), allow_pickle=False) as archive:
        phase_inputs = archive["inputs"]
    for lane in lanes:
        saved = by_iteration[lane["iteration"]]
        assert lane["state"] == saved["packed_state"] and lane["residual"] == saved["residual"]
        if not measure_lane(
            spec,
            output,
            report,
            lane,
            model,
            prior["lanes"][1]["steps"][0],
            captures,
            settings,
            saved["packed_state"],
            phase_inputs,
        ):
            report["status"] = "observed_advection_work_failure"
            break
    else:
        report["status"] = "completed_advection_work_rollout"
    write_result(output, report)


if __name__ == "__main__":
    spec = load(ref(ROOT / (PREFIX + "-specification.json")))
    for key in (
        "producer",
        "transport_producer",
        "one_step_producer",
        "projection_source",
        "inventory_producer",
        "admitted_rollout",
        "allocation_prediction",
        "allocation_oracle",
    ):
        checked(spec[key])
    if len(sys.argv) == 1:
        launch(spec)
    else:
        worker(spec, Path(sys.argv[1]))
