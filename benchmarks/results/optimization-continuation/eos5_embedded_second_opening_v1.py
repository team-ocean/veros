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
STEM = "eos5-embedded-second-opening-v1"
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
    from veros.core import eke, friction, thermodynamics, tke

    from veros import KernelOutput, veros_routine
    from veros.core.density.gsw import gsw_dyn_enthalpy, gsw_rho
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
    outgoing = ocean.prepared.replace_variables(
        ocean.initial, **{key: jnp.asarray(archive[key]) for key in ocean.initial.variables.fields() if key in archive}
    )
    parameters = {
        key.removeprefix("parameter_"): jnp.asarray(value)
        for key, value in archive.items()
        if key.startswith("parameter_")
    }
    pair = ((29, 5), (30, 5))
    faces = sorted(
        {(axis, a, b) for x, y in pair for axis, a, b in (("u", x - 1, y), ("u", x, y), ("v", x, y - 1), ("v", x, y))}
    )
    captures = {}

    def extract(value):
        return jnp.stack(tuple(value[x, y] for x, y in pair))

    def face_extract(u, v):
        fields = dict(u=u, v=v)
        return jnp.stack(tuple(fields[a][x, y] for a, x, y in faces))

    def observe(stage, **fields):
        names = tuple(fields)

        def store(*values):
            assert stage not in captures, stage
            captures[stage] = {k: np.array(v, copy=True) for k, v in zip(names, values, strict=True)}

        jax.debug.callback(store, *fields.values(), ordered=True)

    native_friction = friction.implicit_vert_friction
    native_tracers = thermodynamics.vertmix_tempsalt
    native_eos = thermodynamics.calc_eq_of_state
    native_eke = eke.integrate_eke_kernel
    native_tke = tke.integrate_tke_kernel

    # Change only the donor damping on the two participating columns. The
    # unscaled loss coefficient still supplies the rate delivered to turbulence.
    kernel_path = checked(SPEC["eddy_kernel"])
    kernel_text = kernel_path.read_text()
    target = next(
        n for n in ast.parse(kernel_text).body if isinstance(n, ast.FunctionDef) and n.name == "integrate_eke_kernel"
    )
    replacement = ast.get_source_segment(kernel_text, target)
    line = "    c_int = settings.eke_c_eps * vs.sqrteke / vs.eke_len * vs.maskW"
    assert replacement.count(line) == 1 and replacement.count("settings.dt_tracer * c_int") == 3
    replacement = replacement.replace("settings.dt_tracer * c_int", "settings.dt_tracer * damping")
    replacement = replacement.replace(
        line,
        line
        + """
    transfer = npx.ones_like(c_int)
    transfer = update(transfer, at[29,5], settings.dt_mom/settings.dt_tracer)
    transfer = update(transfer, at[30,5], settings.dt_mom/settings.dt_tracer)
    damping = c_int*transfer
""",
    )
    kernel_scope = dict(vars(eke))
    exec(compile("@veros_kernel\n" + replacement, str(kernel_path), "exec"), kernel_scope)
    paired_eddy = kernel_scope["integrate_eke_kernel"]

    def arrays(record):
        with np.load(checked(record), allow_pickle=False) as f:
            return {key: f[key] for key in f.files}

    candidate = json.loads(checked(SPEC["forced_pair"]).read_text())
    paired = json.loads(checked(SPEC["paired_boundary"]).read_text())
    check(
        candidate["forced_prospective_pair_verified"] and paired["paired_eddy_exchange_verified"],
        "independently admitted replacement and conservative eddy transfer",
    )
    original = arrays(paired["boundaries"])
    endpoints = arrays(candidate["embedded_endpoints"])
    work = arrays(candidate["owner_work"])
    velocities = arrays(candidate["momentum_output"])
    inputs = [arrays(candidate[side + "_input"]) for side in ("west", "east")]
    corrected = [arrays(candidate[side + "_state"]) for side in ("west", "east")]
    owner_cells = [tuple(map(int, row)) for row in work["cells"]]
    dt, tr, rho = (L(settings[k]) for k in ("dt_mom", "dt_tracer", "rho_0"))
    nominal_width = archive["dzw"].astype(L)
    nominal_width[-1] /= 2
    bor = [int(archive["kbot"][cell]) - 1 for cell in pair]

    def extract_owner(field):
        return jnp.stack(tuple(field[x, y] for x, y in owner_cells))

    def read_friction(state):
        vs = state.variables
        observe("friction_open", velocity=face_extract(vs.u[..., vs.tau], vs.v[..., vs.tau]), viscosity=vs.kappaM)
        native = native_friction(state)
        velocity = {"u": native.u, "v": native.v}
        tendency = {"u": native.du_mix, "v": native.dv_mix}
        for axis, x, y in faces:
            key = f"{axis}-{x}-{y}"
            if key not in velocities:
                continue
            data = velocities[key]
            k = vs.u.shape[2] - len(data)
            velocity[axis] = velocity[axis].at[x, y, k:, vs.taup1].set(data)
            current = (jnp.asarray(data) - getattr(vs, axis)[x, y, k:, vs.tau]) / state.settings.dt_mom
            tendency[axis] = tendency[axis].at[x, y, k:].set(current)
        credits = native.K_diss_v
        adjustment = np.asarray(work["native_replacement_rate"] - work["old_native_rate"], dtype=float)
        for i, (x, y) in enumerate(owner_cells):
            credits = credits.at[x, y].add(adjustment[i])
        result = native._replace(
            u=velocity["u"], v=velocity["v"], du_mix=tendency["u"], dv_mix=tendency["v"], K_diss_v=credits
        )
        observe(
            "replaced_friction",
            velocity=face_extract(result.u[..., vs.taup1], result.v[..., vs.taup1]),
            tendency=face_extract(result.du_mix, result.dv_mix),
            credit=extract_owner(result.K_diss_v),
            native_credit=extract_owner(native.K_diss_v),
        )
        return result

    def read_tracers(state):
        vs = state.variables
        observe(
            "tracer_open",
            T=extract(vs.temp[..., vs.taup1]),
            S=extract(vs.salt[..., vs.taup1]),
            surface_T=extract(vs.forc_temp_surface),
            surface_S=extract(vs.forc_salt_surface),
            momentum=face_extract(vs.u[..., vs.taup1], vs.v[..., vs.taup1]),
        )
        native = native_tracers(state)
        temp_low = vs.temp_low.at[..., vs.taup1].set(0.0)
        salt_low = vs.salt_low.at[..., vs.taup1].set(0.0)
        temp, salt, temperature_rate, salinity_rate = (
            getattr(native, k) for k in ("temp", "salt", "dtemp_vmix", "dsalt_vmix")
        )
        for i, (x, y) in enumerate(pair):
            k = bor[i]
            physical = endpoints[f"column{i}_high"]
            low = endpoints[f"column{i}_low"]
            temp_low = temp_low.at[x, y, k:, vs.taup1].set(low[0])
            salt_low = salt_low.at[x, y, k:, vs.taup1].set(low[1])
            temp = temp.at[x, y, k:, vs.taup1].set(physical[0])
            salt = salt.at[x, y, k:, vs.taup1].set(physical[1])
            temperature_rate = temperature_rate.at[x, y, k:].set(
                ((physical[0] - vs.temp[x, y, k:, vs.taup1]) + low[0]) / state.settings.dt_tracer
            )
            salinity_rate = salinity_rate.at[x, y, k:].set(
                ((physical[1] - vs.salt[x, y, k:, vs.taup1]) + low[1]) / state.settings.dt_tracer
            )
        result = native._replace(temp=temp, salt=salt, dtemp_vmix=temperature_rate, dsalt_vmix=salinity_rate)
        observe("tracer_close", T=extract(result.temp[..., vs.taup1]), S=extract(result.salt[..., vs.taup1]))
        return KernelOutput(**result._asdict(), temp_low=temp_low, salt_low=salt_low)

    def read_equation_of_state(state, time_level):
        native = native_eos(state, time_level)
        vs = state.variables
        low_density = jnp.zeros_like(vs.rho_low[..., time_level])
        low_enthalpy = jnp.zeros_like(vs.Hd_low[..., time_level])
        low_stability = jnp.zeros_like(vs.Nsqr_low[..., time_level])
        for i, (x, y) in enumerate(pair):
            k = bor[i]
            index = (x, y, slice(k, None), time_level)
            base = (vs.salt[index], vs.temp[index])
            low = (vs.salt_low[index], vs.temp_low[index])
            pressure = jnp.abs(vs.zt[k:])
            _, rho_part = jax.jvp(lambda s, t: gsw_rho(s, t, pressure), base, low)
            _, enthalpy_part = jax.jvp(lambda s, t: gsw_dyn_enthalpy(s, t, pressure), base, low)
            _, upper_at_lower_pressure = jax.jvp(
                lambda s, t: gsw_rho(s, t, pressure[:-1]),
                tuple(value[1:] for value in base),
                tuple(value[1:] for value in low),
            )
            buoyancy_part = (
                -state.settings.grav / state.settings.rho_0 / vs.dzw[k:-1] * (upper_at_lower_pressure - rho_part[:-1])
            )
            low_density = low_density.at[x, y, k:].set(rho_part)
            low_enthalpy = low_enthalpy.at[x, y, k:].set(enthalpy_part)
            low_stability = low_stability.at[x, y, k:].set(jnp.concatenate((buoyancy_part, buoyancy_part[-1:])))

        observe(
            "equation_of_state",
            density=extract(low_density),
            enthalpy=extract(low_enthalpy),
            stability=extract(low_stability),
        )
        return KernelOutput(
            **native._asdict(),
            rho_low=vs.rho_low.at[..., time_level].set(low_density),
            Hd_low=vs.Hd_low.at[..., time_level].set(low_enthalpy),
            Nsqr_low=vs.Nsqr_low.at[..., time_level].set(low_stability),
        )

    def read_tke(state):
        vs = state.variables
        named = (
            "K_diss_v",
            "P_diss_v",
            "P_diss_adv",
            "P_diss_nonlin",
            "K_diss_bot",
            "eke_diss_tke",
            "eke_diss_iw",
            "forc_tke_surface",
        )
        observe(
            "TKE_open",
            **{key: extract_owner(getattr(vs, key)) for key in named},
            energy=extract_owner(vs.tke[..., vs.tau]),
            prior_advection=extract_owner(vs.dtke[..., vs.taum1]),
        )
        native = native_tke(state)
        physical = native.tke
        loss = native.tke_diss
        surface = native.tke_surf_corr
        for i, (x, y) in enumerate(pair):
            k = bor[i]
            alpha = state.settings.AB_eps
            closing_advection = (1.5 + alpha) * native.dtke[x, y, k:, vs.tau] - (0.5 + alpha) * vs.dtke[
                x, y, k:, vs.taum1
            ]
            physical = physical.at[x, y, k:, vs.taup1].set(
                endpoints[f"column{i}_turbulence"] + state.settings.dt_tracer * closing_advection
            )
            loss = loss.at[x, y, k:].set(corrected[i]["heat"])
            surface = surface.at[x, y].set(0.0)
        result = native._replace(tke=physical, tke_diss=loss, tke_surf_corr=surface)
        observe(
            "TKE_close",
            energy=extract_owner(result.tke[..., vs.taup1]),
            dissipation=extract_owner(result.tke_diss),
            surface_correction=extract_owner(result.tke_surf_corr),
            advection=extract_owner(result.dtke[..., vs.tau]),
        )
        return result

    def read_eke(state):
        vs = state.variables
        ordinary = native_eke(state)
        evolved = paired_eddy(state)
        selection = jnp.zeros_like(vs.kbot, dtype=bool)
        for x, y in pair:
            selection = selection.at[x, y].set(True)
        patch = jnp.where(selection[..., None], evolved.eke[..., vs.taup1], ordinary.eke[..., vs.taup1])
        result = ordinary._replace(
            eke=ordinary.eke.at[..., vs.taup1].set(patch),
            eke_diss_iw=jnp.where(selection[..., None], evolved.eke_diss_iw, ordinary.eke_diss_iw),
        )
        observe(
            "eddy_stock_comparison",
            prior=extract(vs.eke[..., vs.tau]),
            ordinary=extract(ordinary.eke[..., vs.taup1]),
            paired=extract(result.eke[..., vs.taup1]),
            ordinary_rate=extract(ordinary.eke_diss_iw),
            active_rate=extract(result.eke_diss_iw),
            exterior_equal=jnp.all(
                ordinary.eke[..., vs.taup1]
                == jnp.where(selection[..., None], ordinary.eke[..., vs.taup1], result.eke[..., vs.taup1])
            ),
        )
        observe("new_eddy_transfer", iw=extract(result.eke_diss_iw), tke=extract(result.eke_diss_tke))
        return result

    report["stage"] = "ordinary Veros step"
    save()
    friction.implicit_vert_friction = read_friction
    thermodynamics.vertmix_tempsalt = read_tracers
    thermodynamics.calc_eq_of_state = read_equation_of_state
    eke.integrate_eke_kernel = read_eke
    tke.integrate_tke_kernel = read_tke
    try:
        incoming, _ = ocean.prepared.step(outgoing, parameters=parameters)
        jax.block_until_ready(incoming)
        jax.effects_barrier()
    finally:
        friction.implicit_vert_friction = native_friction
        thermodynamics.vertmix_tempsalt = native_tracers
        thermodynamics.calc_eq_of_state = native_eos
        eke.integrate_eke_kernel = native_eke
        tke.integrate_tke_kernel = native_tke
    report["native_steps"] = 1
    ocean.prepared.check_status(incoming)
    check(
        int(incoming.variables.itt) == int(archive["itt"]) + 1
        and float(incoming.variables.time) == float(archive["time"]) + settings["dt_tracer"],
        "ordinary step advances its original clocks and passes native sanity checks",
    )
    check(
        list(captures)
        == [
            "friction_open",
            "replaced_friction",
            "tracer_open",
            "tracer_close",
            "equation_of_state",
            "eddy_stock_comparison",
            "new_eddy_transfer",
            "TKE_open",
            "TKE_close",
        ],
        "full native sequence observed exactly once",
    )

    variables = final_variables = incoming.variables
    final_carry = {
        key: np.asarray(extract(getattr(variables, key)[..., variables.tau]))
        for key in ("temp", "salt", *compensation_units)
    }
    for field, observation in (("rho_low", "density"), ("Hd_low", "enthalpy"), ("Nsqr_low", "stability")):
        check(
            np.array_equal(final_carry[field], captures["equation_of_state"][observation]),
            "the native clock rotation carries the equation-of-state " + observation,
        )
    for i in range(len(pair)):
        for index, (high, low) in enumerate((("temp", "temp_low"), ("salt", "salt_low"))):
            check(
                np.array_equal(final_carry[high][i, bor[i] :], endpoints[f"column{i}_high"][index])
                and np.array_equal(final_carry[low][i, bor[i] :], endpoints[f"column{i}_low"][index]),
                "the native continuation state has both verified tracer parts",
            )
    captures["returned_carry"] = final_carry
    capture_file = OUT / "ordinary-step-boundaries.npz"
    np.savez_compressed(
        capture_file, **{k + "_" + field: v for k, values in captures.items() for field, v in values.items()}
    )
    report["boundaries"] = ref(capture_file)
    report["stage"] = "independent native boundary balances"
    save()
    for stage, fields in (
        ("friction_open", ("velocity", "viscosity")),
        ("tracer_open", ("T", "S", "surface_T", "surface_S")),
    ):
        for name in fields:
            check(
                np.array_equal(captures[stage][name], original[f"{stage}_{name}"]),
                "the verified replacement uses the exact observed opening " + stage + "/" + name,
            )
    actual = captures["replaced_friction"]
    changed = captures["tracer_open"]["momentum"]
    ordinary = captures["friction_open"]["velocity"]
    for i, (axis, x, y) in enumerate(faces):
        key = f"{axis}-{x}-{y}"
        if key not in velocities:
            continue
        n = velocities[key].size
        check(
            np.array_equal(actual["velocity"][i, -n:], velocities[key]),
            "the native pressure solve receives the exact resolved face update",
        )
        u = ordinary[i, -n:].astype(L)
        v = actual["velocity"][i, -n:].astype(L)
        du = actual["tendency"][i, -n:].astype(L)
        check(
            np.max(abs(v - u - dt * du)) <= 500 * np.finfo(float).eps * np.max(abs(u) + abs(v)),
            "native pressure is given the corresponding friction tendency",
        )
    check(np.max(abs(changed - actual["velocity"])) > 1e-8, "the native pressure and other momentum terms are active")
    opening, ending = (captures[key] for key in ("TKE_open", "TKE_close"))
    eddies = captures["eddy_stock_comparison"]
    paired_result = []
    for i, (x, y) in enumerate(owner_cells):
        wet = archive["maskW"][x, y]
        width = nominal_width[wet]
        area = L(archive["area_t"][x, y])
        factor = rho * area
        weights = factor * width

        def work_integral(field):
            return dt * np.dot(weights, field[i, wet].astype(L))

        applied = work_integral(actual["credit"] - actual["native_credit"])
        should_be = dt * np.dot(
            weights, (work["native_replacement_rate"][i, wet] - work["old_native_rate"][i, wet]).astype(L)
        )
        check(abs(applied - should_be) <= L(".01"), "replacement friction credited to this owner exactly once")
        check(np.array_equal(opening["K_diss_v"][i], actual["credit"][i]), "the owner work survives later native terms")
        alpha = L(settings["AB_eps"])
        adv = tr * (
            (L("1.5") + alpha) * ending["advection"][i, wet].astype(L)
            - (L(".5") + alpha) * opening["prior_advection"][i, wet].astype(L)
        )
        external = work_integral(opening["K_diss_bot"] - opening["P_diss_adv"])
        external += factor * dt * (L(opening["forc_tke_surface"][i]) + L(ending["surface_correction"][i]))
        native_eddy = work_integral(opening["eke_diss_iw"] + opening["eke_diss_tke"])
        stock = np.dot(weights, ending["energy"][i, wet].astype(L) - opening["energy"][i, wet].astype(L))
        exchange = external + native_eddy + work_integral(opening["K_diss_v"]) - work_integral(ending["dissipation"])
        if (x, y) not in pair:
            exchange -= work_integral(opening["P_diss_v"] + opening["P_diss_nonlin"])
            check(
                abs(stock - exchange - np.dot(weights, adv)) <= L(".01"),
                "independent exterior native turbulence stock balance",
            )
            continue
        local = pair.index((x, y))
        input_state = inputs[local]
        reference = L(corrected[local]["work"])
        check(
            np.array_equal(opening["energy"][i, wet], input_state["energy"])
            and np.array_equal(opening["prior_advection"][i], original["TKE_open_prior_advection"][local])
            and np.array_equal(ending["advection"][i], original["TKE_close_advection"][local]),
            "the measured opening TKE and native explicit transport are retained exactly",
        )
        check(
            abs(stock - exchange + reference - np.dot(weights, adv)) <= L(".01"),
            "independent embedded turbulent stock with corrected work and native explicit transport",
        )
        check(
            np.all(ending["energy"][i, wet] > 0) and np.all(eddies["paired"][local, wet] >= 0),
            "the embedded pair keeps positive turbulence and nonnegative eddies",
        )
        desired = endpoints[f"column{local}_eddies"].astype(L)
        check(
            abs(np.dot(weights, eddies["paired"][local, wet].astype(L) - desired)) <= L(".01"),
            "the host EKE state contains one paired debit",
        )
        paired_result.append(
            dict(
                cell=[x, y],
                embedded_turbulence_balance_error_J=float(stock - exchange + reference - np.dot(weights, adv)),
            )
        )

    sys.path.insert(0, SPEC["mpmath_path"])
    import mpmath as mp
    from types import SimpleNamespace
    from eos5_column_reference_v2 import exact, functions, finite_energy

    mp.mp.dps = 80
    eos = functions(
        checked(SPEC["eos"]).read_text(), SimpleNamespace(asarray=lambda x: x, maximum=max, sqrt=mp.sqrt, log=mp.log)
    )
    for i, (x, y) in enumerate(pair):
        k = bor[i]
        area = archive["area_t"][x, y]
        old = inputs[i]
        p, h, w = (old[key] for key in ("pressure", "h", "width"))
        start = [[exact(r) + exact(f) for r, f in zip(A, B)] for A, B in zip(old["high"], old["low"])]
        retained = [
            [exact(r) + exact(f) for r, f in zip(high, low, strict=True)]
            for high, low in zip(
                (final_carry["temp"][i, k:], final_carry["salt"][i, k:]),
                (final_carry["temp_low"][i, k:], final_carry["salt_low"][i, k:]),
                strict=True,
            )
        ]
        high_tracers = [list(map(exact, final_carry[key][i, k:])) for key in ("temp", "salt")]
        high_energy = finite_energy(*start, *high_tracers, p, h, rho, area, eos)
        reconstructed_energy = finite_energy(*start, *retained, p, h, rho, area, eos)
        check(
            abs(reconstructed_energy - high_energy) > mp.mpf(str(SPEC["PE_recovery_bound_J"])),
            "the carried low parts materially affect the pressure energy",
        )
        low_enthalpy = list(map(exact, final_carry["Hd_low"][i, k:]))
        model_correction = (
            exact(rho) * exact(area) * sum(exact(dz) * dH for dz, dH in zip(h, low_enthalpy, strict=True))
        )
        check(
            abs(model_correction - (reconstructed_energy - high_energy)) <= mp.mpf(".01"),
            "native equation-of-state enthalpy correction agrees with independent pressure integration",
        )
        rho_low = list(map(exact, final_carry["rho_low"][i, k:]))
        reference_rho = [
            eos["gsw_rho"](sr, tr_, exact(pressure)) - eos["gsw_rho"](sh, th, exact(pressure))
            for tr_, sr, th, sh, pressure in zip(*retained, *high_tracers, p, strict=True)
        ]
        scale = max(map(abs, reference_rho))
        check(
            scale > 0
            and max(abs(a - b) for a, b in zip(rho_low, reference_rho, strict=True)) <= mp.mpf("1e-9") * scale,
            "native density correction agrees with independent evaluation",
        )
        paired_result[i]["native_enthalpy_correction_error_J"] = float(
            abs(model_correction - (reconstructed_energy - high_energy))
        )
        compensated = [
            [exact(r) + exact(f) for r, f in zip(A, B)]
            for A, B in zip(endpoints[f"column{i}_high"], endpoints[f"column{i}_low"])
        ]
        for j, key in enumerate(("T", "S")):
            inventory = sum(exact(v) * (b - a) for v, a, b in zip(h, start[j], retained[j]))
            expected = exact(tr) * exact(old["surface_tracer_flux"][j])
            scale = max(mp.mpf(1), abs(sum(exact(v) * a for v, a in zip(h, start[j]))))
            check(
                abs(inventory - expected) <= mp.mpf("1e-12") * scale,
                "original embedded tracer inventory with surface flux",
            )
        compensated_energy = finite_energy(*start, *compensated, p, h, rho, area, eos)
        represented_energy = finite_energy(*start, *retained, p, h, rho, area, eos)
        check(
            abs(compensated_energy - represented_energy) <= mp.mpf(str(SPEC["PE_recovery_bound_J"])),
            "live tracer carry meets the original finite pressure energy bound",
        )
        density_work = mp.mpf(0)
        for j, kh in enumerate(corrected[i]["input_kh"][:-1]):
            pressure = exact(p[j])
            dn = 0
            for T, S in (start, retained):
                dn += eos["gsw_rho"](S[j + 1], T[j + 1], pressure) - eos["gsw_rho"](S[j], T[j], pressure)
            N = -exact(settings["grav"]) / (2 * exact(rho) * exact(old["d"][j])) * dn
            density_work += exact(rho) * exact(area) * exact(tr) * exact(kh) * N * exact(w[j])
        mismatch = abs(density_work - exact(corrected[i]["work"]))
        paired_result[i]["represented_work_error_J"] = float(mismatch)
        report["embedded_columns"] = paired_result
        save()
        check(mismatch <= mp.mpf(".01"), "original independent work precision from live two-part tracer storage")
    report.update(
        status="verified",
        stage="complete",
        one_captured_boundary_embedded_step_verified=True,
        candidate_steps=1,
        scope="One native step at the identical opening with fixed precomputed physical products. The returned state retains both tracer parts and the equation-of-state contributions for the selected columns. Consumption by the next step and live generation at a moving boundary remain separate.",
    )
    from veros import VerosSetup
    from veros.routines import tracing_context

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
    resume_file = OUT / "accepted-state.npz"
    np.savez_compressed(resume_file, **{key: np.asarray(value) for key, value in final_variables.items()})
    report["accepted_state"] = ref(resume_file)

    @jax.jit
    def open_native(variables):
        state = ocean.prepared._make_state(variables, parameters)
        with tracing_context(), state.variables.unlock():
            return dynamics_to_tracers(ocean.sim, state)

    opened = open_native(final_variables)
    jax.block_until_ready(opened)
    check(
        int(opened.itt) == int(final_variables.itt) and float(opened.time) == float(final_variables.time),
        "native opening advances no timestep",
    )
    check(
        all(
            np.array_equal(getattr(opened, k)[..., opened.tau], getattr(final_variables, k)[..., final_variables.tau])
            for k in ("temp_low", "salt_low")
        ),
        "opening reached by carrying both parts forward from the accepted state",
    )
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
        scope="One previously accepted captured-boundary step and one next prevertical opening. The native explicit tracer transport propagates the small tracer parts at fixed native momentum and surface forcing. The second corrected vertical solve, eddy and turbulence stages, corrections to momentum and forcing from the low parts, and rollout acceptance are separate.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "native_steps", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
