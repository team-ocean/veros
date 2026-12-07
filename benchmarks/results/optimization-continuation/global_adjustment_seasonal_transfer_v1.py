"""Test the revised 4° turbulence budget under the native seasonal cycle."""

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
from global_adjustment_seasonal_forcing_v1 import check_research_controls_are_zero, reconstruct, records, verify
from global_adjustment_tke_projection_v1 import project
from passage_prescribed_density_runtime_v1 import checked, ref

PREFIX = "global-adjustment-seasonal-transfer-v1"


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
    with tempfile.TemporaryDirectory(prefix="veros-seasonal-transfer-") as temporary:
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
    if result["status"] not in ("completed_seasonal_transfer", "observed_seasonal_transfer_failure"):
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


def measure(spec, output, report, model, captures, settings, ocean):
    import jax

    from benchmarks.ad_demos.__main__ import write_result

    prep = load(spec["preparation"])
    with np.load(checked(spec["seasonal_state"]), allow_pickle=False) as archive:
        projected = project(prep, archive["state"], report)
        inputs = archive["inputs"]
    restored = np.asarray(model.inputs.pack(model.inputs.unpack(inputs)))
    np.testing.assert_array_equal(restored, inputs)
    carry, parameters = model.construct(projected, inputs)
    variables = carry.variables
    assert [int(getattr(variables, key)) for key in ("time", "itt", "tau", "taum1", "taup1")] == [0, 3, 0, 1, 2]
    check_research_controls_are_zero(variables)
    with np.load(checked(spec["phase_arrays"]), allow_pickle=False) as phase:
        for name in ("maskT", "maskW"):
            np.testing.assert_array_equal(np.asarray(getattr(variables, name)), phase[name])
        for name in ("area_t", "zt", "dzw"):
            np.testing.assert_allclose(np.asarray(getattr(variables, name)), phase[name], rtol=2e-13, atol=1e-14)
    area = np.asarray(variables.area_t)[2:-2, 2:-2]
    wet = np.asarray(variables.maskW)[2:-2, 2:-2]
    incoming = np.asarray(variables.tke)[2:-2, 2:-2, :, 0]
    assert np.all(incoming[wet] >= 0)
    eke_history = np.asarray(variables.eke)[2:-2, 2:-2]
    assert np.all(eke_history[wet] >= 0)
    report["incoming_minimum_eke_by_slot_m2_s2"] = eke_history[wet].min(axis=0).tolist()
    report["incoming_zero_tke_columns"] = int(np.count_nonzero(wet[..., -1] & ~np.any(wet & (incoming > 0), axis=-1)))
    forcing = records(variables)
    dt, rho = settings["dt_tracer"], settings["rho_0"]
    assert dt == 86400
    margin, substeps = spec["sign_margin_m2_s2"], spec["transport_substeps"]
    for step in range(1, spec["budget"]["ordinary_steps"] + 1):
        day = step - 1
        expected_forcing = reconstruct(forcing, carry.variables, day, rho)
        carry = model.advance(carry, parameters, 1)
        report["ordinary_steps"] = step
        jax.effects_barrier()
        assert set(captures) == {"tke", "tracer", "transport", "advection"}
        tke_stage, tracer, transport, advection = (
            captures.pop(name) for name in ("tke", "tracer", "transport", "advection")
        )
        vs = carry.variables
        assert float(vs.time) == step * dt and int(vs.itt) == 3 + step
        np.testing.assert_array_equal(wet, tke_stage["water"])
        np.testing.assert_array_equal(incoming[wet], tke_stage["input_tke"][wet])
        forcing_budget = verify(expected_forcing, tracer, tke_stage, vs, wet[..., -1], area, rho)
        current = int(vs.tau)
        raw = tke_stage["sol"]
        final = np.asarray(vs.tke)[2:-2, 2:-2, :, current]
        eke = np.asarray(vs.eke)[2:-2, 2:-2, :, current]
        surface_clamped = raw.copy()
        surface_clamped[..., -1] = np.maximum(0, raw[..., -1])
        volume = np.where(wet, area[..., None] * tke_stage["occupied_width"], 0)
        expected, max_unit_delta, cfl = oracle(transport, surface_clamped, volume, dt, substeps)
        stock = float(np.sum(rho * volume * (np.abs(final) + np.abs(surface_clamped)), dtype=np.longdouble))
        budget = inventory(final - surface_clamped, volume, rho, stock, spec["roundoff_ulps"])
        row = dict(
            step=step,
            forcing_day=day,
            time_seconds=float(vs.time),
            raw_minimum_m2_s2=float(raw[wet].min()),
            final_minimum_m2_s2=float(final[wet].min()),
            eke_minimum_m2_s2=float(eke[wet].min()),
            raw_negative_levels=int(np.count_nonzero(wet & (raw < -margin))),
            final_negative_levels=int(np.count_nonzero(wet & (final < -margin))),
            eke_negative_levels=int(np.count_nonzero(wet & (eke < -margin))),
            transport_only_negative_levels=int(np.count_nonzero(wet & (raw >= -margin) & (final < -margin))),
            maximum_active_diffusivity_m2_s=float(tracer["kappaH"][wet].max()),
            maximum_full_step_volume_imbalance_fraction=max_unit_delta,
            maximum_substep_outgoing_fraction=cfl,
            maximum_surface_tke_correction_m3_s3=float(np.max(np.asarray(vs.tke_surf_corr)[2:-2, 2:-2])),
            forcing_budget=forcing_budget,
            transport_inventory=budget,
        )
        report["steps"].append(row)
        if cfl > 1:
            row["failure_gate"] = "transport_cfl"
        elif not all(np.isfinite(field[wet]).all() for field in (raw, final, eke)):
            row["failure_gate"] = "nonfinite_energy"
        elif row["raw_negative_levels"]:
            row["failure_gate"] = "implicit_tke_source"
        elif row["final_negative_levels"] or not budget["passes"]:
            row["failure_gate"] = "tke_transport"
        elif row["eke_negative_levels"]:
            row["failure_gate"] = "eke_positivity"
        elif row["maximum_surface_tke_correction_m3_s3"] > 0:
            row["failure_gate"] = "surface_tke_floor"
        row["work_budget"] = verify_work(tke_stage, advection, volume, settings)
        if cfl <= 1:
            np.testing.assert_allclose(final[wet], expected[wet], rtol=2e-13, atol=1e-15)
        if "failure_gate" in row or step in spec["payload_steps"]:
            path = ROOT / PREFIX / f"step-{step}.npz"
            with path.open("xb") as archive:
                np.savez_compressed(
                    archive,
                    **tke_stage,
                    **transport,
                    **advection,
                    kappaH=tracer["kappaH"],
                    final=final,
                    eke=eke,
                    volume=volume,
                )
            assert path.stat().st_size <= spec["budget"]["step_payload_bytes"]
            row["arrays"] = ref(path)
        if step % 30 == 0:
            observations = np.asarray(ocean.observe(carry))
            row["observables"] = {
                key: float(observations[getattr(ocean, f"{key}_index")]) for key in ("heat", "acc", "amoc")
            }
        if "failure_gate" in row:
            report["status"] = "observed_seasonal_transfer_failure"
            break
        if step % 10 == 0 or step == 1:
            write_result(output, report)
        incoming = final
    else:
        report["status"] = "completed_seasonal_transfer"
    write_result(output, report)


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
    seasonal = load(spec["seasonal_archive"])
    assert seasonal["model_settings"] == settings
    source_delta = {
        name
        for name, digest in proof["source_sha256"].items()
        if seasonal["provenance"]["source_sha256"].get(name) != digest
    }
    assert source_delta == {"benchmarks/ad_demos/triage.py"}
    assert seasonal["provenance"]["runtime"]["linear_solver"] == runtime_settings.linear_solver
    assert not settings["enable_streamfunction"]
    assert settings["enable_partial_cells"] and not settings["enable_idemix"]
    substeps = spec["transport_substeps"]
    report = dict(
        status="running",
        ordinary_steps=0,
        AD_calls=0,
        steps=[],
        archived_year=spec["seasonal_year"],
        pressure_solver=runtime_settings.linear_solver,
        independently_checked_forcing=True,
        specification=ref(ROOT / (PREFIX + "-specification.json")),
        producer=ref(__file__),
        clocks_seconds=dict(tracer=settings["dt_tracer"], momentum=settings["dt_mom"]),
    )
    write_result(output, report)
    ocean = ResearchOcean({**parent["config"], "device": "cpu"}, CASES["geometry_seasonal"])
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
    checkpoint = next(row for row in seasonal["years"] if row["year"] == spec["seasonal_year"])
    assert checkpoint["packed_state"] == spec["seasonal_state"]
    measure(spec, output, report, model, captures, settings, ocean)


if __name__ == "__main__":
    spec = load(ref(ROOT / (PREFIX + "-specification.json")))
    for key in (
        "producer",
        "transport_producer",
        "one_step_producer",
        "projection_source",
        "inventory_producer",
        "seasonal_archive",
        "seasonal_state",
        "forcing_oracle",
        "allocation_oracle",
    ):
        checked(spec[key])
    if len(sys.argv) == 1:
        launch(spec)
    else:
        worker(spec, Path(sys.argv[1]))
