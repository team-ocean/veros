"""Only the first64 native fine-step responses for temporal cost admission."""

import ast
import copy
import hashlib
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
import numpy as np
from scipy.optimize import brentq
from benchmarks.ad_demos.provenance import collect
from native_finite_energy_policy_v1 import install, simulation

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
SPEC_PATH = ROOT / "native-finite-energy-temporal-pilot-v1-specification.json"
SPEC = json.loads(SPEC_PATH.read_text())
OUT = ROOT / "native-finite-energy-temporal-pilot-v1-cpu"
OUT.mkdir(exist_ok=False)
STARTED = time.perf_counter()
LD = np.longdouble


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


report = dict(status="running", stage="admission", producer=ref(__file__), specification=ref(SPEC_PATH),
    policy=SPEC["policy"], steps=[], native_steps_requested=0, native_steps_completed=0,
    maximum_column_TS_pairs=0, AD_calls=0, full_temporal_campaign_admitted=False,
    timing=dict(setup_seconds=0., lowering_seconds=0., compilation_seconds=0., stepping_seconds=0.,
                status_seconds=0., snapshot_seconds=0., independent_validation_seconds=0.))


def save():
    report["seconds"] = time.perf_counter() - STARTED
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def snapshot(label, carry):
    started = time.perf_counter()
    path = OUT / (label + ".npz")
    assert not path.exists()
    schema = dict(variables=list(carry.variables.fields()), diagnostics={}, carry_flags=[])
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        def write(name, value):
            value = np.asarray(value)
            with archive.open(name + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, value, allow_pickle=False)

        for name, value in carry.variables.items():
            write(name, value)
        for diagnostic, variables in carry.diagnostics.items():
            schema["diagnostics"][diagnostic] = list(variables.fields())
            for name, value in variables.items():
                write("diagnostic_" + diagnostic + "_" + name, value)
        for name in carry._fields:
            if name in ("variables", "diagnostics"):
                continue
            schema["carry_flags"].append(name)
            write("carry_" + name, getattr(carry, name))
    report["timing"]["snapshot_seconds"] += time.perf_counter() - started
    assert sum(item.stat().st_size for item in OUT.glob("*.npz")) <= SPEC["budget"]["maximum_snapshot_bytes"]
    return ref(path), schema


save()
try:
    checked(SPEC["policy"])
    primal = json.loads(checked(SPEC["primal"]).read_text())
    timescales = json.loads(checked(SPEC["timescales"]).read_text())
    reference = next(row for row in primal["runs"] if row["label"] == "limited-1")
    assert timescales["selected_step_counts"] == [256, 512, 1024]
    assert timescales["selected_dt_seconds"] == [14.0625, 7.03125, 3.515625]
    for name, digest in primal["provenance"]["source_sha256"].items():
        if name.startswith("veros/"):
            assert ref(REPO / name)["sha256"] == digest, name
    started = time.perf_counter()
    policy = install()
    report["research_policy"] = {name: value for name, value in policy.items() if not callable(value)}
    model = simulation(dt_seconds=14.0625, prandtl=1.)
    prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
    carry = prepared.pack(model.state)
    report["settings"] = settings = dict(model.state.settings.items())
    report["timing"]["setup_seconds"] = time.perf_counter() - started
    with np.load(checked(reference["initial"]), allow_pickle=False) as old:
        matches = {name: bool(np.array_equal(np.asarray(value), old[name])) for name, value in carry.variables.items()}
    assert all(matches.values())
    report["original_initial_variables_bitwise"] = matches
    report["initial"], report["carry_schema"] = snapshot("initial", carry)
    report["provenance"] = collect(dict(setup="native_finite_energy_temporal_pilot_v1", device="cpu"),
                                    source_directory=OUT / "sources")

    # Reuse only independently authored audit functions, never a producer.
    prior = json.loads(checked(SPEC["physical_verification"]).read_text())
    audit_path = checked(prior["producer"])
    constants = {}
    source = REPO / "veros/core/density/linear_eq.py"
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            constants[node.targets[0].id] = eval(compile(ast.Expression(node.value), str(source), "eval"), {}, constants)
    names = {"norm", "solve", "matrix", "feature", "shear_source", "audit"}
    functions = [copy.deepcopy(node) for node in ast.parse(audit_path.read_text()).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(functions) == len(names)
    audit_globals = dict(np=np, LD=LD, brentq=brentq, settings=settings, constants=constants, checked=checked,
        BT=LD(constants["betaT"]), BS=LD(constants["betaS"]), RHO_EOS=LD(constants["rho0"]),
        DT=LD(settings["dt_mom"]), RHO=LD(settings["rho_0"]), GRAV=LD(settings["grav"]))
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[])), str(audit_path), "exec"), audit_globals)

    report["stage"] = "lower_and_compile"
    save()
    parameters = prepared.validate_parameters(None)
    inputs = prepared.validate_step_inputs(None)
    started = time.perf_counter()
    lowered = prepared._compiled_step.lower(carry, parameters, inputs)
    report["timing"]["lowering_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    executable = lowered.compile()
    report["timing"]["compilation_seconds"] = time.perf_counter() - started
    report["compilation_scope"] = "Explicit JAX lower/compile wall time, including any persistent-cache lookup. No cache-hit inference. The identical executable then performs all64native steps."
    previous = report["initial"]
    report["stage"] = "native_prefix"
    save()
    for index in range(64):
        report["native_steps_requested"] += 1
        report["maximum_column_TS_pairs"] += 200
        assert report["native_steps_requested"] <= 64 and report["maximum_column_TS_pairs"] <= 12_800
        started = time.perf_counter()
        prepared.check_configuration()
        carry, records = executable(carry, parameters, inputs)
        jax.block_until_ready(carry)
        step_seconds = time.perf_counter() - started
        report["timing"]["stepping_seconds"] += step_seconds
        started = time.perf_counter()
        prepared.check_status(carry)
        report["timing"]["status_seconds"] += time.perf_counter() - started
        report["native_steps_completed"] += 1
        endpoint, schema = snapshot(f"step-{index + 1:03d}", carry)
        assert schema == report["carry_schema"]
        started = time.perf_counter()
        features, physical = audit_globals["audit"](previous, endpoint, f"pilot-{index + 1}", strict=False)
        validation_seconds = time.perf_counter() - started
        report["timing"]["independent_validation_seconds"] += validation_seconds
        assert np.isfinite(features).all()
        report["steps"].append(dict(step=index + 1, time_seconds=float(carry.variables.time),
            initial=previous, endpoint=endpoint, native_step_seconds=step_seconds,
            independent_validation_seconds=validation_seconds, physical=physical))
        previous = endpoint
        save()
    assert float(carry.variables.time) == 900.
    post_compile = (report["timing"]["stepping_seconds"] + report["timing"]["status_seconds"]
                    + report["timing"]["snapshot_seconds"] + report["timing"]["independent_validation_seconds"])
    report.update(status="measured", stage="pilot_complete", final=previous,
        final_native_time_seconds=900., post_compile_whole_step_seconds=post_compile / 64,
        pure_native_step_seconds=report["timing"]["stepping_seconds"] / 64,
        remaining_full_campaign_native_evaluations=1728,
        same_cost_linear_remaining_seconds_estimate=1728 * post_compile / 64,
        decision="Only the first64coarse native steps are complete. Reuse this exact full-carry prefix after source/runtime/input validation if root admits the remaining common-horizon campaign from measured costs. No fullstage admission, temporal adequacy or physical adoption is inferred by this worker.")
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({name: report.get(name) for name in ("status", "stage", "seconds", "native_steps_completed", "post_compile_whole_step_seconds")}), flush=True)
