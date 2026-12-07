"""Consume the verified corrected physical products inside one ordinary Veros step."""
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
STEM = "eos5-embedded-momentum-isolation-v2"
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

    from veros import VerosSetup
    from veros.routines import tracing_context

    def stage_prefix(path, function_name, next_timer, namespace, output):
        definition = next(
            node
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.FunctionDef) and node.name == function_name
        )
        definition.decorator_list = []
        if function_name == "_step_dynamics":
            main = next(node for node in definition.body if isinstance(node, ast.With))
            outer = main.body
            del definition.body[definition.body.index(main) + 1 :]
        else:
            outer = definition.body
        timer = next(
            node
            for node in outer
            if isinstance(node, ast.With)
            and isinstance(node.items[0].context_expr, ast.Subscript)
            and isinstance(node.items[0].context_expr.slice, ast.Constant)
            and node.items[0].context_expr.slice.value == next_timer
        )
        del outer[outer.index(timer) :]
        definition.body.append(ast.Return(ast.Name(output, ast.Load())))
        module = ast.fix_missing_locations(ast.Module(body=[definition], type_ignores=[]))
        ns = dict(namespace)
        exec(compile(module, str(path), "exec"), ns)
        return ns[function_name]

    # The native momentum update uses current high fields. This trial measures
    # conditional tracer transport at that fixed momentum and forcing.
    dynamics_to_tracers = stage_prefix(
        checked(SPEC["dynamics_source"]),
        "_step_dynamics",
        "thermodynamics",
        vars(sys.modules[VerosSetup.__module__]),
        "vs",
    )
    from veros.core import friction

    report["stage"] = "fixed-viscosity-friction forecast"
    save()
    feedback = json.loads(checked(SPEC["feedback_decision"]).read_text())
    check(feedback["verified"], "reuse the verified material combined momentum response")
    full = arrays(feedback["amplified_differences"])
    base_native = arrays(feedback["captured_sources"])

    faces = sorted(
        {(axis, a, b) for x, y in pair for axis, a, b in (("u", x - 1, y), ("u", x, y), ("v", x, y - 1), ("v", x, y))}
    )
    active = tuple((i, face) for i, face in enumerate(faces) if np.any(archive["mask" + face[0].upper()][face[1:]]))
    check(len(active) == 5, "retain the original five wet face supports")
    reference = friction.implicit_vert_friction

    def hold_wet_faces(state):
        vs = state.variables
        result = reference(state)
        velocities = {key: getattr(result, key) for key in ("u", "v")}
        tendencies = {key: getattr(result, "d" + key + "_mix") for key in ("u", "v")}
        for i, (axis, x, y) in active:
            velocities[axis] = velocities[axis].at[x, y, :, vs.taup1].set(base_native["friction_close_velocity"][i])
            tendencies[axis] = tendencies[axis].at[x, y, :].set(base_native["friction_close_tendency"][i])
        return result._replace(u=velocities["u"], v=velocities["v"], du_mix=tendencies["u"], dv_mix=tendencies["v"])

    @jax.jit
    def run_prefix(variables):
        state = ocean.prepared._make_state(variables, parameters)
        with tracing_context(), state.variables.unlock():
            opened = dynamics_to_tracers(ocean.sim, state)
        momentum = jnp.stack(tuple(getattr(opened, axis)[x, y, :, opened.taup1] for axis, x, y in faces))
        return momentum, opened.itt, opened.time

    radii = SPEC["radii"]
    corrections = ("temp", "salt", "rho", "Hd", "Nsqr")
    velocities = {}
    friction.implicit_vert_friction = hold_wet_faces
    try:
        for scale in (0, *[sign * radius for radius in radii for sign in (-1, 1)]):
            perturbed = ocean.prepared.replace_variables(ocean.initial, **{k: jnp.asarray(v) for k, v in saved.items()})
            perturbed = ocean.prepared.replace_variables(
                perturbed, **{name: jnp.asarray(saved[name] + scale * saved[name + "_low"]) for name in corrections}
            )
            momentum, itt, step_time = jax.device_get(run_prefix(perturbed.variables))
            check(
                int(itt) == int(saved["itt"]) and float(step_time) == float(saved["time"]),
                "the momentum prefix advances no timestep",
            )
            velocities[scale] = momentum
    finally:
        friction.implicit_vert_friction = reference

    output = OUT / "fixed-friction-momentum.npz"
    np.savez_compressed(output, **{str(scale): value for scale, value in velocities.items()})
    report["momentum_profiles"] = ref(output)
    report["native_openings"] = len(velocities)
    results = []
    for i, (axis, x, y) in active:
        wet = saved["mask" + axis.upper()][x, y]
        w = rho * L(saved["area_" + axis][x, y]) * saved["dzt"][wet].astype(L)
        velocity = base_native["tracer_open_momentum"][i, wet].astype(L)
        base_change = velocities[0][i, wet].astype(L) - velocity
        check(
            abs(np.dot(w, base_change * (velocity + base_change / 2))) <= L(".01"),
            "fixed-friction zero perturbation reproduces the observed kinetic energy",
        )

        def kinetic(direction):
            return np.dot(w * velocity, direction)

        held = []
        native = []
        isolated = []
        for scale in radii:
            direction = (velocities[scale][i, wet].astype(L) - velocities[-scale][i, wet].astype(L)) / (2 * scale)
            held.append(kinetic(direction))
            native.append(kinetic(full[f"{scale}_tracer_open_momentum"][i, wet].astype(L)))
            isolated.append(kinetic(full[f"{scale}_friction_close_velocity"][i, wet].astype(L)))
        error = abs(held[0] - held[1])
        max_work = max(map(abs, held))
        min_work = min(map(abs, held))
        check(error <= L(".01"), "independent radii resolve retained momentum work")
        if max_work + error <= L(".01"):
            state = "resolved below work floor"
        elif min_work - error > L(".01") and held[0] * held[1] > 0:
            state = "material after friction is held"
        else:
            state = "unresolved"
        results.append(
            dict(
                face=[axis, x, y],
                fixed_friction_work_J=list(map(float, held)),
                ordinary_work_J=list(map(float, native)),
                isolated_friction_work_J=list(map(float, isolated)),
                classification=state,
            )
        )
        report["faces"] = results
        save()
    check(
        all(row["classification"] != "unresolved" for row in results),
        "separate retained momentum from the replaced friction at the original work precision",
    )
    report.update(
        status="verified",
        stage="complete",
        momentum_isolation_verified=True,
        requires_retained_momentum=any(row["classification"] == "material after friction is held" for row in results),
        scope="Independent native momentum prefixes at the accepted second opening, with the five participating friction tendencies and isolated updates held at their measured values. The surviving response includes any active hydrostatic and native pressure effects. This is conditional on held friction and advances no corrected step.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "native_steps", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
