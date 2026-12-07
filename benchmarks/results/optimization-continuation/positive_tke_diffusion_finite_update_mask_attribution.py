"""Attribute the finite-update error with base-trajectory forcing masks."""

from pathlib import Path
import ast
import hashlib
import json
import os
import sys
import time
import traceback
import zipfile

root = Path(__file__).resolve().parent
parent = root / "positive-tke-diffusion-ten-year-adjoint/result.json"
adjoint = json.loads(parent.read_text())
assert adjoint["status"] == "passed" and all(row["passed"] for row in adjoint["checks"])
long_path = Path(adjoint["parent"]["path"])
assert hashlib.sha256(long_path.read_bytes()).hexdigest() == adjoint["parent"]["sha256"]
trajectory = json.loads(long_path.read_text())
initial_path = Path(trajectory["initial_parent"]["path"])
assert hashlib.sha256(initial_path.read_bytes()).hexdigest() == trajectory["initial_parent"]["sha256"]
annual = json.loads(initial_path.read_text())
physics = Path(annual["physics_parent"]["path"]).parent / "physics"
for name, digest in adjoint["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
directory = root / "positive-tke-diffusion-finite-update-mask-attribution"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
sys.path.insert(0, str(physics))
os.environ.update(
    JAX_PLATFORMS="cuda,cpu",
    XLA_PYTHON_CLIENT_PREALLOCATE="false",
    JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu",
)
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean, balanced_surface_flux
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = dict(adjoint["config"])
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    measurements=[],
    state_snapshots=[],
    adopted=False,
    completed_case=False,
    new_ad_trajectories=0,
    scope="Replay the ordinary base trajectory and one 1e-3 forcing update while freezing both "
    "stock ice and research eligibility masks to each day's base decision. Preserve all state-dependent "
    "raw fluxes and zero-budget research projection. Compare the counterfactual with the source-bound "
    "native finite-update result. This is causal diagnosis, not an adopted forcing policy or full-case completion.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    with zipfile.ZipFile(adjoint["provenance"]["source_snapshot"]) as archive:
        old = {name: archive.read(name).decode() for name in archive.namelist() if name.startswith("benchmarks/")}
    changes = {
        name
        for name in set(adjoint["provenance"]["source_sha256"]) | set(report["provenance"]["source_sha256"])
        if adjoint["provenance"]["source_sha256"].get(name) != report["provenance"]["source_sha256"].get(name)
    }
    assert changes <= {
        "benchmarks/ad_demos/common.py",
        "benchmarks/ad_demos/responses.py",
        "benchmarks/ad_demos/triage.py",
    }, changes
    for name, removed in (
        ("benchmarks/ad_demos/common.py", "gradient_checks"),
        ("benchmarks/ad_demos/responses.py", "audit"),
    ):

        def retained(source):
            tree = ast.parse(source)
            if removed == "audit":
                for node in tree.body:
                    if isinstance(node, ast.ClassDef) and node.name == "Response":
                        node.body = [
                            item for item in node.body if not isinstance(item, ast.FunctionDef) or item.name != removed
                        ]
            else:
                tree.body = [
                    item for item in tree.body if not isinstance(item, ast.FunctionDef) or item.name != removed
                ]
            return ast.dump(tree)

        assert retained(old[name]) == retained(Path(name).read_text()), name
    report["source_changes"] = sorted(changes)
    report["source_compatibility"] = (
        "All forward physics, controls and response methods match; only the unused gradient audit and evidence index differ."
    )
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    assert dict(ocean.sim.state.settings.items()) == trajectory["response_settings"]
    initial = annual["native_prepared_initial_snapshot"]
    path = Path(initial["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == initial["sha256"]
    with np.load(path) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    provider.activate("forward")
    gradient = np.asarray(adjoint["gradient"])
    norm = float(np.linalg.norm(gradient))
    direction = jnp.asarray(gradient / norm)
    observations = {row["step"]: row for row in adjoint["observation_records"]}
    baseline = float(np.mean([observations[step]["heat"] for step in (1200, 2400, 3600)]))
    report.update(direction=np.asarray(direction).tolist(), gradient_norm=norm, baseline_mean_heat=baseline)
    save()

    @jax.jit
    def forcing_data(variables):
        time = variables.time
        year = 360 * 86400.0
        spacing = year / 12
        phase = time % year
        n1 = jnp.asarray(phase // spacing, dtype="int")
        n2 = (n1 + 1) % 12
        f2 = (phase - spacing * n1) / spacing
        f1 = 1 - f2
        surface = variables.temp[..., -1, variables.tau]
        wet = variables.maskT[..., -1]
        sst = f1 * variables.sst_clim[..., n1] + f2 * variables.sst_clim[..., n2]
        qnec = f1 * variables.qnec[..., n1] + f2 * variables.qnec[..., n2]
        qnet = f1 * variables.qnet[..., n1] + f2 * variables.qnet[..., n2]
        sss = f1 * variables.sss_clim[..., n1] + f2 * variables.sss_clim[..., n2]
        heat = (qnet + qnec * (sst - surface)) * wet / 3991.86795711963 / ocean.sim.state.settings.rho_0
        salt = (sss - variables.salt[..., -1, variables.tau]) * wet * variables.dzt[-1] / (30 * 86400.0)
        ice = (surface * wet < -1.8) & (heat < 0)
        eligible = wet & (surface >= -1.8)
        seasonal = jnp.cos(2 * jnp.pi * time / year)
        extra_heat = (variables.research_heat_mean + seasonal * variables.research_heat_seasonal) * wet
        extra_salt = (variables.research_salt_mean + seasonal * variables.research_salt_seasonal) * wet
        return heat, salt, ice, eligible, extra_heat, extra_salt

    def forcing_inputs(carry, data, ice, eligible):
        heat, salt, _, _, extra_heat, extra_salt = data
        extra_heat = balanced_surface_flux(extra_heat, eligible, carry.variables.area_t)
        extra_salt = balanced_surface_flux(extra_salt, eligible, carry.variables.area_t)
        return dict(
            forc_temp_surface=jnp.where(ice, 0.0, heat)
            + extra_heat / 3991.86795711963 / ocean.sim.state.settings.rho_0,
            forc_salt_surface=jnp.where(ice, 0.0, salt) + extra_salt,
        )

    native_parent = root / "positive-tke-diffusion-finite-updates/result.json"
    native = json.loads(native_parent.read_text())
    assert native["status"] == "measured"
    assert native["parent"] == report["parent"]
    native_row = next(row for row in native["measurements"] if row["epsilon"] == 1e-3)
    report["native_parent"] = dict(
        path=str(native_parent), sha256=hashlib.sha256(native_parent.read_bytes()).hexdigest()
    )
    recovery_parent = root / "positive-tke-ice-branch-recovery/result.json"
    recovery = json.loads(recovery_parent.read_text())
    helper = Path(recovery["producer"]["path"])
    assert hashlib.sha256(helper.read_bytes()).hexdigest() == recovery["producer"]["sha256"]
    report["forcing_formula_source"] = recovery["producer"]
    epsilon = 1e-3
    base, bp = provider.controls(jnp.zeros(4), 0, 0)
    trial, tp = provider.controls(epsilon * direction, 0, 0)
    row = dict(
        epsilon=epsilon,
        observations=[],
        differing_stock_ice_decisions=0,
        differing_research_eligibility_decisions=0,
        first_mask_difference=None,
    )
    report["measurements"].append(row)
    save()
    for step in range(1, 3601):
        bd = forcing_data(base.variables)
        td = forcing_data(trial.variables)
        ice_changes = int(np.count_nonzero(np.asarray(bd[2]) != np.asarray(td[2])))
        eligible_changes = int(np.count_nonzero(np.asarray(bd[3]) != np.asarray(td[3])))
        row["differing_stock_ice_decisions"] += ice_changes
        row["differing_research_eligibility_decisions"] += eligible_changes
        if (ice_changes or eligible_changes) and row["first_mask_difference"] is None:
            row["first_mask_difference"] = dict(step=step, stock_ice=ice_changes, research_eligibility=eligible_changes)
            save()
        inputs = forcing_inputs(trial, td, bd[2], bd[3])
        base, _ = ocean.prepared.step(base, parameters=bp)
        trial, _ = ocean.prepared.step(trial, parameters=tp, step_inputs=inputs)
        for label, carry in (("base", base), ("counterfactual", trial)):
            if int(carry.failure_code):
                report.update(native_failure_step=step, native_failure_case=label)
                save()
                ocean.prepared.check_status(carry)
        if step in (1200, 2400, 3600):
            bv = ocean.observe(base)
            value = ocean.observe(trial)
            for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
                np.testing.assert_allclose(float(bv[index]), observations[step][name], rtol=1e-13, atol=1e-13)
            row["observations"].append(
                dict(step=step, heat=float(value[ocean.heat_index]), amoc=float(value[ocean.amoc_index]))
            )
            save()
            print(json.dumps(dict(step=step, heat=row["observations"][-1]["heat"])), flush=True)
    mean = float(np.mean([item["heat"] for item in row["observations"]]))
    actual, predicted = mean - baseline, epsilon * norm
    row.update(
        mean_heat=mean,
        actual_change=actual,
        predicted_change=predicted,
        prediction_error=abs(actual - predicted),
        native_prediction_error=native_row["prediction_error"],
        prediction_tolerance=native_row["prediction_tolerance"],
        prediction_passed=bool(abs(actual - predicted) <= native_row["prediction_tolerance"]),
        defect_reduction_factor=native_row["prediction_error"] / max(abs(actual - predicted), 1e-30),
    )
    checks = Checks()
    area = float(jnp.sum(ocean.area))
    checks.close(
        "applied heat redistribution budget",
        trial.variables.research_heat_input / (20 * area * 3600 * ocean.dt),
        0,
        atol=1e-8,
    )
    checks.close(
        "applied salinity redistribution budget",
        trial.variables.research_salt_input / (3.5e-6 * area * 3600 * ocean.dt),
        0,
        atol=1e-8,
    )
    row["checks"] = checks.items
    for label, carry, parameters in (("base", base, bp), ("counterfactual", trial, tp)):
        path = directory / f"state-3600-{label}.npz"
        arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update(
            {"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None}
        )
        np.savez_compressed(path, **arrays)
        report["state_snapshots"].append(
            dict(case=label, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        )
    report["status"] = "measured"
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
