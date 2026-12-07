"""Continue the fixed native common-hour experiment using its saved prefix."""

import copy
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.environ["JAX_PLATFORMS"] = "cpu"
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from native_finite_energy_policy_v1 import install, simulation
from native_finite_energy_temporal_saved_v1 import ref, checked, auditor, accounting, allocation, gates

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
SPEC_PATH = ROOT / "native-finite-energy-temporal-continuation-v2-specification.json"
SPEC = json.loads(SPEC_PATH.read_text())
OUT = ROOT / "native-finite-energy-temporal-continuation-v2-cpu"
OUT.mkdir(exist_ok=False)
STARTED = time.perf_counter()
report = dict(status="running", producer=ref(__file__), specification=ref(SPEC_PATH),
              levels=[], native_steps_requested=0, native_steps_completed=0, maximum_new_column_TS_pairs=0,
              reused_native_steps=64, AD_calls=0, snapshot_bytes=0, timing=dict(setup_seconds=0., lowering_seconds=0.,
              compilation_seconds=0., stepping_seconds=0., snapshot_seconds=0., independent_validation_seconds=0.,
              report_IO_seconds=0.))


def save():
    started = time.perf_counter()
    report["seconds"] = time.perf_counter() - STARTED
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    report["timing"]["report_IO_seconds"] += time.perf_counter() - started


def snapshot(path, carry):
    started = time.perf_counter()
    assert not path.exists()
    schema = dict(variables=list(carry.variables.fields()), diagnostics={}, carry_flags=[])
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        def write(name, value):
            with archive.open(name + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
        for name, value in carry.variables.items():
            write(name, value)
        for diagnostic, values in carry.diagnostics.items():
            schema["diagnostics"][diagnostic] = list(values.fields())
            for name, value in values.items():
                write("diagnostic_" + diagnostic + "_" + name, value)
        for name in carry._fields:
            if name not in ("variables", "diagnostics"):
                schema["carry_flags"].append(name)
                write("carry_" + name, getattr(carry, name))
    report["timing"]["snapshot_seconds"] += time.perf_counter() - started
    report["snapshot_bytes"] += path.stat().st_size
    assert report["snapshot_bytes"] <= SPEC["budget"]["maximum_snapshot_bytes"]
    return ref(path), schema


def restore(item, template, schema):
    with np.load(checked(item), allow_pickle=False) as saved:
        expected = set(schema["variables"]) | {"carry_" + name for name in schema["carry_flags"]}
        expected |= {"diagnostic_" + diagnostic + "_" + name
                     for diagnostic, fields in schema["diagnostics"].items() for name in fields}
        assert set(saved.files) == expected
        variables = copy.copy(template.variables)
        with variables.unlock():
            variables.update({name: jnp.asarray(saved[name]) for name in schema["variables"]})
        diagnostics = {}
        for diagnostic, fields in schema["diagnostics"].items():
            values = copy.copy(template.diagnostics[diagnostic])
            with values.unlock():
                values.update({name: jnp.asarray(saved["diagnostic_" + diagnostic + "_" + name]) for name in fields})
            diagnostics[diagnostic] = values
        carry = template._replace(variables=variables, diagnostics=diagnostics,
            **{name: jnp.asarray(saved["carry_" + name]) for name in schema["carry_flags"]})
        # Compare the complete restored carry, including diagnostic schedules and flags.
        for name, value in carry.variables.items():
            assert np.array_equal(np.asarray(value), saved[name]), name
        for diagnostic, values in carry.diagnostics.items():
            for name, value in values.items():
                assert np.array_equal(np.asarray(value), saved["diagnostic_" + diagnostic + "_" + name])
        for name in schema["carry_flags"]:
            assert np.array_equal(np.asarray(getattr(carry, name)), saved["carry_" + name])
        return carry


save()
try:
    for key in ("policy", "saved_accounting", "pilot_producer", "proposal"):
        checked(SPEC[key])
    pilot = json.loads(checked(SPEC["pilot"]).read_text())
    prefix_verification = json.loads(checked(SPEC["pilot_verification"]).read_text())
    assert prefix_verification["status"] == "verified"
    assert pilot["status"] == "measured" and pilot["native_steps_completed"] == 64
    assert pilot["final_native_time_seconds"] == 900.
    primal = json.loads(checked(SPEC["primal"]).read_text())
    old = next(row for row in primal["runs"] if row["label"] == "limited-1")
    for name, digest in pilot["provenance"]["source_sha256"].items():
        if name.startswith("veros/"):
            assert ref(REPO / name)["sha256"] == digest, name
    report["pilot"] = SPEC["pilot"]
    report["policy"] = SPEC["policy"]
    policy = install()
    report["research_policy"] = {name: value for name, value in policy.items() if not callable(value)}
    for level_index, (count, dt) in enumerate(zip((256, 512, 1024), (14.0625, 7.03125, 3.515625))):
        started = time.perf_counter()
        model = simulation(dt_seconds=dt, prandtl=1.)
        prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
        carry = prepared.pack(model.state)
        settings = dict(model.state.settings.items())
        for name, value in settings.items():
            if name not in ("dt_mom", "dt_tracer", "runlen"):
                assert value == pilot["settings"][name], name
        with np.load(checked(old["initial"]), allow_pickle=False) as original:
            assert list(carry.variables.fields()) == pilot["carry_schema"]["variables"]
            for name, value in carry.variables.items():
                assert np.array_equal(np.asarray(value), original[name]), name
        report["timing"]["setup_seconds"] += time.perf_counter() - started
        directory = OUT / f"steps-{count}"
        directory.mkdir()
        level = dict(steps=count, dt_seconds=dt, settings=settings, new_native_steps_completed=0)
        report["levels"].append(level)
        level["initial"], level["carry_schema"] = snapshot(directory / "initial.npz", carry)
        assert level["carry_schema"] == pilot["carry_schema"]
        level["provenance"] = collect(dict(setup="native_finite_energy_temporal_continuation_v2", device="cpu"),
                                         source_directory=directory / "sources")
        for name in ("runtime", "versions", "native_extensions", "cpu_affinity"):
            assert level["provenance"][name] == pilot["provenance"][name], name
        scope = auditor(SPEC["physical_verification"], settings)
        rows = []
        start = 0
        previous = level["initial"]
        if level_index == 0:
            for row in pilot["steps"]:
                checked(row["initial"])
                checked(row["endpoint"])
                rows.append(dict(row, accounting=accounting(row["initial"], row["endpoint"], settings, scope), reused=True))
            assert len(rows) == 64
            carry = restore(pilot["final"], carry, pilot["carry_schema"])
            prepared.check_status(carry)
            assert float(carry.variables.time) == 900. and int(carry.variables.itt) == 64
            previous, start = pilot["final"], 64
            level["prefix"] = dict(report=SPEC["pilot"], full_carry_restored_bitwise=True, steps=64)
        parameters = prepared.validate_parameters(None)
        inputs = prepared.validate_step_inputs(None)
        started = time.perf_counter()
        lowered = prepared._compiled_step.lower(carry, parameters, inputs)
        report["timing"]["lowering_seconds"] += time.perf_counter() - started
        started = time.perf_counter()
        executable = lowered.compile()
        report["timing"]["compilation_seconds"] += time.perf_counter() - started
        journal = directory / "steps.jsonl"
        with journal.open("x") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
            stream.flush()
            for index in range(start, count):
                report["native_steps_requested"] += 1
                report["maximum_new_column_TS_pairs"] += 200
                assert report["native_steps_requested"] <= 1728
                assert report["maximum_new_column_TS_pairs"] <= 345600
                started = time.perf_counter()
                prepared.check_configuration()
                carry, records = executable(carry, parameters, inputs)
                jax.block_until_ready(carry)
                prepared.check_status(carry)
                step_seconds = time.perf_counter() - started
                report["timing"]["stepping_seconds"] += step_seconds
                report["native_steps_completed"] += 1
                level["new_native_steps_completed"] += 1
                endpoint, schema = snapshot(directory / f"step-{index + 1:04d}.npz", carry)
                assert schema == level["carry_schema"]
                started = time.perf_counter()
                features, physical = scope["audit"](previous, endpoint, f"steps{count}-{index + 1}", strict=False)
                assert np.isfinite(features).all()
                metrics = accounting(previous, endpoint, settings, scope)
                report["timing"]["independent_validation_seconds"] += time.perf_counter() - started
                row = dict(step=index + 1, time_seconds=float(carry.variables.time), initial=previous, endpoint=endpoint,
                           native_step_seconds=step_seconds, physical=physical, accounting=metrics, reused=False)
                rows.append(row)
                started = time.perf_counter()
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                report["timing"]["report_IO_seconds"] += time.perf_counter() - started
                previous = endpoint
                if (index + 1) % 16 == 0:
                    save()
            assert float(carry.variables.time) == 3600. and int(carry.variables.itt) == count
        level.update(journal=ref(journal), final=previous, allocation=allocation(level["initial"], previous, rows, settings, scope))
        save()
    assert report["native_steps_completed"] == 1728
    old_scope = auditor(SPEC["physical_verification"], old["settings"])
    _, old_physical = old_scope["audit"](old["initial"], old["endpoint"], "preserved-hourly", strict=False)
    old_row = dict(physical=old_physical, accounting=accounting(old["initial"], old["endpoint"], old["settings"], old_scope))
    report["preserved_hourly"] = dict(initial=old["initial"], endpoint=old["endpoint"],
        allocation=allocation(old["initial"], old["endpoint"], [old_row], old["settings"], old_scope))
    report["temporal_gates"] = gates([level["allocation"] for level in report["levels"]], report["preserved_hourly"]["allocation"])
    report.update(status="measured", stage="common_horizon_complete", combined_native_steps=1792,
                  combined_maximum_column_TS_pairs=358400,
                  decision="Preserve the numerical gate result and original hourly control. No additional timesteps, AD, physics change or production adoption is admitted.")
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({name: report.get(name) for name in ("status", "stage", "seconds", "native_steps_completed", "temporal_gates")}), flush=True)
