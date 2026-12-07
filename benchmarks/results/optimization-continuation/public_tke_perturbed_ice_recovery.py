"""Locate a hard ice-forcing branch difference without replaying an AD trajectory."""

from pathlib import Path
import hashlib
import json
import os
import sys
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "public-tke-perturbed-control-resume/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "stopped_derivative_gate" and prior["stop_day"] == 360
directory = root / "public-tke-perturbed-ice-recovery"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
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
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean, balanced_surface_flux
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = dict(prior["config"], steps=360, spinup_steps=0)
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    adopted=False,
    restart_snapshots=[],
    snapshots=[],
    eligibility_events=[],
    measurements=[],
    new_ad_trajectories=0,
    scope="Forward-only lockstep replay of base and coarser complete forcing pair from response day 240. "
    "Stop at the first differing stock ice mask, save both sides, and compare one-step finite differences "
    "with a transported incoming secant. A forcing-input counterfactual freezes both ice and research "
    "eligibility masks to the base decision. This is local attribution, not a model remedy or full-case proof.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    provider.activate("forward")
    template, parameter_template = provider.controls(jnp.zeros(4), 0, 0)
    assert dict(ocean.sim.state.settings.items()) == prior["response_settings"]
    epsilon = max(prior["retained_epsilons"])
    index = prior["retained_epsilons"].index(epsilon)
    report["epsilon"] = epsilon
    carries = []
    parameters = []
    for label in ("base", f"plus-{index}", f"minus-{index}"):
        record = next(row for row in prior["prior_pass_snapshots"] if row["step"] == 240 and row["case"] == label)
        assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
        report["restart_snapshots"].append(record)
        with np.load(record["path"]) as archive:
            carries.append(
                ocean.prepared.replace_variables(
                    template, **{name: jnp.asarray(archive[name]) for name in template.variables.fields()}
                )
            )
            parameters.append(
                {
                    name: jnp.asarray(archive["parameter_" + name]) if value is not None else None
                    for name, value in parameter_template.items()
                }
            )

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

    def snapshot(step, label, carry, params):
        path = directory / f"state-{step}-{label}.npz"
        arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update({"parameter_" + name: np.asarray(value) for name, value in params.items() if value is not None})
        np.savez_compressed(path, **arrays)
        report["snapshots"].append(
            dict(step=step, case=label, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        )

    def field_norms(states):
        result = {}
        for name, mask in (("temp", "maskT"), ("salt", "maskT"), ("tke", "maskW"), ("eke", "maskW")):
            wet = getattr(states[0].variables, mask)[2:-2, 2:-2]
            value = (
                getattr(states[1].variables, name)[2:-2, 2:-2, :, states[1].variables.tau]
                - getattr(states[2].variables, name)[2:-2, 2:-2, :, states[2].variables.tau]
            ) / (2 * epsilon)
            result[name] = float(jnp.linalg.norm(value * wet))
        return result

    for step in range(241, 361):
        forcing = [forcing_data(carry.variables) for carry in carries]
        masks = [np.asarray(row[2]) for row in forcing]
        eligible = [np.asarray(row[3]) for row in forcing]
        different = (masks[0] != masks[1]) | (masks[0] != masks[2])
        different[:2] = different[-2:] = False
        different[:, :2] = different[:, -2:] = False
        eligibility = (eligible[0] != eligible[1]) | (eligible[0] != eligible[2])
        if np.any(eligibility[2:-2, 2:-2]):
            report["eligibility_events"].append(dict(step=step, count=int(np.count_nonzero(eligibility[2:-2, 2:-2]))))
        before_norms = field_norms(carries)
        after = []
        for carry, params in zip(carries, parameters):
            updated, _ = ocean.prepared.step(carry, parameters=params)
            ocean.prepared.check_status(updated)
            after.append(updated)
        report["measurements"].append(
            dict(
                step=step,
                incoming_secant_norms=before_norms,
                output_secant_norms=field_norms(after),
                ice_mask_differences=int(np.count_nonzero(different)),
            )
        )
        if np.any(different):
            locations = np.argwhere(different)
            report["trigger_step"] = step
            report["locations"] = []
            for i, j in locations:
                report["locations"].append(
                    dict(
                        full_index=[int(i), int(j)],
                        cases=[
                            dict(
                                case=label,
                                surface_temperature=float(carry.variables.temp[i, j, -1, carry.variables.tau]),
                                raw_heat_flux=float(data[0][i, j]),
                                ice_mask=bool(data[2][i, j]),
                                eligible=bool(data[3][i, j]),
                            )
                            for label, carry, data in zip(("base", "plus", "minus"), carries, forcing)
                        ],
                    )
                )
                incoming_temperature_secant = float(
                    (
                        carries[1].variables.temp[i, j, -1, carries[1].variables.tau]
                        - carries[2].variables.temp[i, j, -1, carries[2].variables.tau]
                    )
                    / (2 * epsilon)
                )
                margin = abs(report["locations"][-1]["cases"][0]["surface_temperature"] + 1.8)
                report["locations"][-1].update(
                    incoming_temperature_secant=incoming_temperature_secant,
                    linearized_threshold_radius=(
                        margin / abs(incoming_temperature_secant) if incoming_temperature_secant else None
                    ),
                )

            for label, before, next_carry, params, data in zip(
                ("base", "plus", "minus"), carries, after, parameters, forcing
            ):
                snapshot(step - 1, label + "-before", before, params)
                snapshot(step, label + "-after", next_carry, params)
                expected = forcing_inputs(before, data, data[2], data[3])
                for name, value in expected.items():
                    np.testing.assert_allclose(getattr(next_carry.variables, name), value, rtol=1e-12, atol=1e-18)
            save()
            provider.activate("tangent")
            point = jnp.asarray(prior["control_point"])
            _, (tangent_template, _) = jax.jvp(lambda z: provider.controls(z, 0, 0), (point,), (jnp.zeros_like(point),))
            seed = ocean.prepared.replace_variables(
                tangent_template,
                **{
                    name: (getattr(carries[1].variables, name) - getattr(carries[2].variables, name)) / (2 * epsilon)
                    for name, value in tangent_template.variables.items()
                    if value.dtype != jax.dtypes.float0
                },
            )
            dp = {
                name: (parameters[1][name] - parameters[2][name]) / (2 * epsilon) if value is not None else None
                for name, value in parameters[0].items()
            }
            _, transported = provider.tangent_step(carries[0], parameters[0], seed, dp)
            counterfactual = []
            for label, carry, params, data in zip(("base", "plus", "minus"), carries, parameters, forcing):
                inputs = forcing_inputs(carry, data, forcing[0][2], forcing[0][3])
                result, _ = ocean.prepared.step(carry, parameters=params, step_inputs=inputs)
                ocean.prepared.check_status(result)
                counterfactual.append(result)
                snapshot(step, label + "-fixed-masks", result, params)
            report["incoming_secant_transport"] = []
            for name, mask in (("temp", "maskT"), ("salt", "maskT"), ("tke", "maskW"), ("eke", "maskW")):
                wet = np.asarray(getattr(after[0].variables, mask)[2:-2, 2:-2]) > 0
                ad = np.asarray(getattr(transported.variables, name)[2:-2, 2:-2, :, after[0].variables.tau])
                native = np.asarray(
                    (
                        getattr(after[1].variables, name)[2:-2, 2:-2, :, after[1].variables.tau]
                        - getattr(after[2].variables, name)[2:-2, 2:-2, :, after[2].variables.tau]
                    )
                    / (2 * epsilon)
                )
                fixed = np.asarray(
                    (
                        getattr(counterfactual[1].variables, name)[2:-2, 2:-2, :, counterfactual[1].variables.tau]
                        - getattr(counterfactual[2].variables, name)[2:-2, 2:-2, :, counterfactual[2].variables.tau]
                    )
                    / (2 * epsilon)
                )
                report["incoming_secant_transport"].append(
                    dict(
                        field=name,
                        transported_norm=float(np.linalg.norm(ad[wet])),
                        native_defect_norm=float(np.linalg.norm((native - ad)[wet])),
                        fixed_mask_defect_norm=float(np.linalg.norm((fixed - ad)[wet])),
                    )
                )
            report.update(status="measured", new_tangent_steps=1)
            save()
            break
        carries = after
        if step % 30 == 0:
            save()
    else:
        report.update(status="no_ice_mask_difference", last_step=360)
        save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
