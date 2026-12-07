"""Measure two-part tracer transport at the next selected original native opening."""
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
STEM = "eos5-embedded-common-large-negative-second-opening-v1"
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
    from veros.core import thermodynamics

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
        "eke_low": "m^2/s^2",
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
    bor = [int(archive["kbot"][cell]) - 1 for cell in pair]

    def extract(value):
        return jnp.stack(tuple(value[x, y] for x, y in pair))

    def arrays(record):
        with np.load(checked(record), allow_pickle=False) as data:
            return dict(data)

    candidate = json.loads(checked(SPEC["forced_pair"]).read_text())
    inputs = [arrays(candidate[side + "_input"]) for side in ("west", "east")]
    check(candidate["signed_first_prospective_pair_verified"] and candidate["control"] == SPEC["control"],
          "carry the original selected original control to its second opening")

    accepted = json.loads(checked(SPEC["accepted_record"]).read_text())
    check(accepted["first_common_native_correction_verified"],
          "start from the independently accepted first signed native state")
    saved = arrays(accepted["completed_state"])
    prior = arrays(accepted["boundaries"])
    tau = int(saved["tau"])
    check(
        all(
            np.array_equal(np.stack([saved[key][x, y, :, tau] for x, y in pair]), prior["returned_carry_" + key])
            for key in ("temp", "salt", *compensation_units)
        ),
        "retained state exactly reproduces the verified tracer and equation-of-state carry",
    )
    final_variables = ocean.prepared.replace_variables(
        ocean.initial, **{k: jnp.asarray(v) for k, v in saved.items()}
    ).variables
    report["accepted_state"] = accepted["completed_state"]

    from types import SimpleNamespace
    from veros import VerosSetup
    from veros.routines import tracing_context

    sys.path.insert(0, SPEC["mpmath_path"])
    import mpmath as mp
    from eos5_column_reference_v2 import exact, functions, finite_energy

    mp.mp.dps = 80
    eos = functions(
        checked(SPEC["eos"]).read_text(),
        SimpleNamespace(asarray=lambda x: x, maximum=max, sqrt=mp.sqrt, log=mp.log),
    )
    report.update(status="running", stage="prevertical opening after the accepted compensated step")
    save()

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
    tracers_to_mixing = stage_prefix(
        checked(SPEC["thermodynamics_source"]),
        "thermodynamics",
        "vmix",
        vars(thermodynamics),
        "vs",
    )

    @jax.jit
    def open_native(variables):
        state = ocean.prepared._make_state(variables, parameters)
        with tracing_context(), state.variables.unlock():
            return dynamics_to_tracers(ocean.sim, state)

    import ctypes
    import gc

    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    opened = open_native(final_variables)
    jax.block_until_ready(opened)
    check(
        int(opened.itt) == int(final_variables.itt) and float(opened.time) == float(final_variables.time),
        "native opening advances no timestep",
    )
    check(
        all(
            np.array_equal(getattr(opened, k)[..., opened.tau], getattr(final_variables, k)[..., final_variables.tau])
            for k in ("temp_low", "salt_low", "eke_low")
        ),
        "opening reached by carrying both parts forward from the accepted state",
    )
    prefix_file = OUT / "native-state-before-thermodynamics.npz"
    np.savez_compressed(prefix_file, **{name: np.asarray(value) for name, value in opened.items()})
    report["native_prethermodynamic_state"] = ref(prefix_file)
    jax.clear_caches()

    def prevertical(variables, temperature, salinity):
        state = ocean.prepared._make_state(variables, parameters)
        with tracing_context(), state.variables.unlock():
            state.variables.temp = temperature
            state.variables.salt = salinity
            result = tracers_to_mixing(state)
        return result.temp[..., result.taup1], result.salt[..., result.taup1]

    base = opened.temp, opened.salt
    low = opened.temp_low, opened.salt_low

    @jax.jit
    def propagate(variables, high, perturbation):
        return jax.jvp(lambda t, s: prevertical(variables, t, s), high, perturbation)

    independent = jax.jit(prevertical)
    relocated_high, relocated_low = jax.device_get(propagate(opened, base, low))
    baseline = jax.device_get(independent(opened, *base))
    for high, plain in zip(relocated_high, baseline, strict=True):
        check(np.array_equal(high, plain), "transport perturbation leaves the ordinary high calculation unchanged")
    check(
        all(np.all(np.isfinite(value)) for value in relocated_low),
        "transport of both small tracer contributions remains finite",
    )

    explicit_surface = [
        np.asarray(extract(getattr(opened, field))) for field in ("forc_temp_surface", "forc_salt_surface")
    ]
    radii = tuple(SPEC["independent_radii"])
    approximations = []
    for radius in radii:
        positive = tuple(high + radius * offset for high, offset in zip(base, low, strict=True))
        negative = tuple(high - radius * offset for high, offset in zip(base, low, strict=True))
        plus = jax.device_get(independent(opened, *positive))
        minus = jax.device_get(independent(opened, *negative))
        approximations.append(tuple((u - v) / (2.0 * radius) for u, v in zip(plus, minus, strict=True)))

    output = OUT / "next-opening.npz"
    np.savez_compressed(
        output,
        prevertical_high=np.stack(relocated_high),
        prevertical_low=np.stack(relocated_low),
        source_temp=explicit_surface[0],
        source_salt=explicit_surface[1],
        viscosity=np.asarray(opened.kappaM),
        friction_work=np.asarray(opened.K_diss_v),
        finite_difference=np.asarray(approximations),
    )
    report["next_opening"] = ref(output)
    old_low = tuple(np.asarray(x[..., opened.tau]) for x in low)
    comparisons = []
    for i, (x, y) in enumerate(pair):
        k = bor[i]
        row = lambda fields: [list(map(exact, field[x, y, k:])) for field in fields]
        base_column = row(relocated_high)
        p, h = (inputs[i][field] for field in ("pressure", "h"))
        area = archive["area_t"][x, y]

        def energy(offsets):
            state = [
                [v + e for v, e in zip(vals, correction, strict=True)]
                for vals, correction in zip(base_column, row(offsets), strict=True)
            ]
            return finite_energy(*base_column, *state, p, h, rho, area, eos)

        unadvanced = energy(old_low)
        transported = energy(relocated_low)
        changes = [abs(energy(finite_difference) - transported) for finite_difference in approximations]
        comparisons.append(
            dict(
                cell=[x, y],
                transported_pressure_energy_J=float(transported),
                ignored_transport_error_J=float(abs(unadvanced - transported)),
                pressure_energy_discrepancies_J=list(map(float, changes)),
            )
        )
        report["transport"] = comparisons
        save()
        check(
            all(error <= mp.mpf(".01") for error in changes),
            "independent centered transport estimates resolve the carried pressure-energy contribution",
        )
    report.update(
        status="verified",
        stage="complete",
        next_opening_transport_verified=True,
        scope="The original selected original trajectory reaches its independently measured second prevertical opening. The native explicit tracer transport propagates the small tracer parts at fixed measured native momentum and surface forcing. The second corrected vertical solve, eddy and turbulence stages, corrections to momentum and forcing from the low parts, and rollout acceptance are separate.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "native_steps", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
