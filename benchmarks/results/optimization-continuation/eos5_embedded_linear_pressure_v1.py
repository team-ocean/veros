"""Verify the isolated native streamfunction response to compensated density."""
from pathlib import Path
import ast
import hashlib
import json
import os
import sys
import traceback
import time

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-linear-pressure-v1"
SP = B / (STEM + "-specification.json")
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
L = np.longdouble
EPS = L(np.finfo(float).eps)
started = time.perf_counter()
report = dict(status="running", stage="admission", checks=[], native_steps=0, candidate_steps=0)


def ref(p):
    p = Path(p)
    with p.open("rb") as f:
        return dict(path=str(p), sha256=hashlib.file_digest(f, "sha256").hexdigest())


def checked(item):
    p = Path(item["path"])
    assert ref(p) == item, p
    return p


def save():
    report["seconds"] = time.perf_counter() - started
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(value, name):
    report["checks"].append(dict(name=name, passed=bool(value)))
    save()
    assert value, name


try:
    checked(SPEC["producer"])
    for source in SPEC["sources"]:
        checked(source)
    meta = json.loads(checked(SPEC["historical"]).read_text())
    with np.load(checked(SPEC["state"]), allow_pickle=False) as f:
        archive = {key: f[key] for key in f.files}
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["VEROS_ASSET_DIR"] = SPEC["asset_directory"]
    sys.path.insert(0, SPEC["source_root"])
    from benchmarks.ad_demos.baseline import configure

    configure("cpu")
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean

    from veros import veros_routine
    from veros.setups.global_4deg import GlobalFourDegreeSetup
    from veros.variables import T_GRID, TIMESTEPS, Variable

    config = dict(meta["config"], device="cpu")
    compensation_units = {
        "temp_low": "deg C",
        "salt_low": "g/kg",
        "rho_low": "kg/m^3",
        "Hd_low": "m^2/s^2",
        "Nsqr_low": "s^-2",
    }
    native_parameters = GlobalFourDegreeSetup.set_parameter

    @veros_routine
    def introduce_compensation(self, state):
        native_parameters(self, state)
        for field, units in compensation_units.items():
            state.var_meta[field] = Variable(field, T_GRID + TIMESTEPS, units, write_to_restart=True)

    GlobalFourDegreeSetup.set_parameter = introduce_compensation
    try:
        ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    finally:
        GlobalFourDegreeSetup.set_parameter = native_parameters
    settings = dict(ocean.sim.state.settings.items())
    check(settings == meta["response_settings"], "all original ordinary-step settings and clocks")
    check(
        int(archive["failure_code"]) == 0 and len([r for r in meta["comparisons"] if r["step"] == 3600]) == 1,
        "same admitted native archived state",
    )
    parameters = {
        key.removeprefix("parameter_"): jnp.asarray(value)
        for key, value in archive.items()
        if key.startswith("parameter_")
    }
    pair = ((29, 5), (30, 5))
    rho = L(settings["rho_0"])

    def arrays(record):
        with np.load(checked(record), allow_pickle=False) as data:
            return dict(data)

    failed = json.loads(checked(SPEC["previous_result"]).read_text())
    accepted = json.loads(checked(SPEC["accepted_record"]).read_text())
    check(
        failed["native_steps"] == 1 and accepted["one_captured_boundary_embedded_step_verified"],
        "reuse the captured native state from the independently accepted replay",
    )
    check("native opening advances no timestep" in failed["error"], "retain the first prefix stop failure")
    saved = arrays(failed["accepted_state"])
    prior = arrays(accepted["boundaries"])
    tau = int(saved["tau"])
    check(
        all(
            np.array_equal(np.stack([saved[key][x, y, :, tau] for x, y in pair]), prior["returned_carry_" + key])
            for key in ("temp", "salt", *compensation_units)
        ),
        "retained state exactly reproduces the verified tracer and equation-of-state carry",
    )
    report["accepted_state"] = failed["accepted_state"]

    final_variables = ocean.prepared.replace_variables(
        ocean.initial, **{key: jnp.asarray(value) for key, value in saved.items()}
    ).variables
    from veros.routines import tracing_context

    from veros.core.external import solve_streamfunction

    report["stage"] = "native pressure response to the retained density"
    save()
    feedback = json.loads(checked(SPEC["feedback_decision"]).read_text())
    isolated = json.loads(checked(SPEC["fixed_friction_result"]).read_text())
    check(
        feedback["verified"] and isolated["momentum_isolation_verified"] and isolated["requires_retained_momentum"],
        "measure the density response at the verified opening with material non-friction momentum",
    )
    perturbed = arrays(isolated["momentum_profiles"])
    base_native = arrays(feedback["captured_sources"])
    check(ocean.prepared._template.settings.enable_streamfunction, "same native streamfunction mode")

    velocities = ("u", "v")
    pressure_fields = ("du", "dv", "du_mix", "dv_mix", "psi", "dpsi", "dpsin", "p_hydro")
    output_fields = (*velocities, "du", "dv", "psi", "dpsi", "dpsin", "p_hydro")
    zeros = {key: jnp.zeros_like(getattr(final_variables, key)) for key in (*velocities, *pressure_fields)}

    @jax.jit
    def solve_density(density):
        state = ocean.prepared._make_state(final_variables, parameters)
        with tracing_context(), state.variables.unlock():
            state.variables.update(zeros)
            state.variables.rho = density
            solve_streamfunction(state)
        return {key: getattr(state.variables, key) for key in output_fields}, state._solver_residual_ok

    direction = {}
    radii = SPEC["radii"]
    for scale in (0, *radii):
        pressure, ok = jax.device_get(solve_density(jnp.asarray(scale * saved["rho_low"])))
        report["linear_solves"] = len(direction) + 1
        check(ok, "the native pressure solver passes its original residual check")
        check(all(np.isfinite(value).all() for value in pressure.values()), "pressure response and tendency are finite")
        direction[scale] = pressure
    check(
        all(np.count_nonzero(value) == 0 for value in direction[0].values()),
        "zero retained density produces zero pressure and momentum",
    )

    output = OUT / "linear-pressure-correction.npz"
    physical = {name: value / radii[-1] for name, value in direction[radii[-1]].items()}
    np.savez_compressed(output, **physical)
    report["pressure_correction"] = ref(output)
    report["stage"] = "independent resolved velocity and momentum-work comparison"
    save()

    faces = sorted(
        {(axis, a, b) for x, y in pair for axis, a, b in (("u", x - 1, y), ("u", x, y), ("v", x, y - 1), ("v", x, y))}
    )
    rows = []
    taup1 = int(saved["taup1"])
    for i, (axis, x, y) in enumerate(faces):
        wet = saved["mask" + axis.upper()][x, y]
        if not np.any(wet):
            continue
        mass = rho * L(saved["area_" + axis][x, y]) * saved["dzt"][wet].astype(L)
        native_velocity = base_native["tracer_open_momentum"][i, wet].astype(L)

        def work(delta):
            return np.dot(mass, delta * (native_velocity + delta / 2))

        comparison = []
        for scale in radii:
            projected = direction[scale][axis][x, y, wet, taup1].astype(L) / scale
            observed = (perturbed[str(scale)][i, wet].astype(L) - perturbed[str(-scale)][i, wet].astype(L)) / (
                2 * scale
            )
            error = abs(work(projected) - work(observed))
            check(error <= L(".01"), "isolated density pressure reproduces the independently observed work")
            comparison.append(float(error))
        offset = physical[axis][x, y, wet, taup1].astype(L)
        rounded = (native_velocity + offset).astype(float).astype(L) - native_velocity
        error = abs(work(offset) - work(rounded))
        rows.append(
            dict(
                face=[axis, x, y],
                residual_work_J=comparison,
                rounded_velocity_work_error_J=float(error),
                binary64_adequate=bool(error <= L(".01")),
            )
        )
        report["faces"] = rows
        save()
    check(len(rows) == 5, "compare all originally affected wet momentum faces")
    report.update(
        status="verified",
        stage="complete",
        independent_density_pressure_response_verified=True,
        existing_velocity_fields_adequate_at_measured_opening=all(row["binary64_adequate"] for row in rows),
        scope="An isolated native streamfunction calculation with only the retained density direction reproduces the independent fixed-friction momentum work. The correction is stored for the full grid. Rounding is evaluated at the measured native velocity. The corrected second step and its actual post-friction momentum remain to be verified.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "native_steps", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
