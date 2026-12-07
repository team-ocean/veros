"""Retain and verify the compensated donor at the second controlled opening."""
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
STEM = "eos5-embedded-common-small-positive-second-eddy-v1"
SP = B / (STEM + "-specification.json")
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
L = np.longdouble
EPS = L(np.finfo(float).eps)
start = time.perf_counter()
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
    report["seconds"] = time.perf_counter() - start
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
        original_archive = dict(f)
    continuation = json.loads(checked(SPEC["transport_record"]).read_text())
    check(continuation["next_opening_transport_verified"], "same verified controlled second opening")
    with np.load(checked(continuation["accepted_state"]), allow_pickle=False) as f:
        archive = dict(f)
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

    config = dict(meta["config"], device="cpu")
    from veros import veros_routine
    from veros.setups.global_4deg import GlobalFourDegreeSetup
    from veros.variables import T_GRID, TIMESTEPS, Variable

    native_parameters = GlobalFourDegreeSetup.set_parameter

    @veros_routine
    def introduce_eddy_stock(self, state):
        native_parameters(self, state)
        state.var_meta["eke_low"] = Variable(
            "Eddy stock low part", T_GRID + TIMESTEPS, "m^2/s^2", write_to_restart=True
        )

    GlobalFourDegreeSetup.set_parameter = introduce_eddy_stock
    try:
        ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    finally:
        GlobalFourDegreeSetup.set_parameter = native_parameters
    settings = dict(ocean.sim.state.settings.items())
    check(settings == meta["response_settings"], "all original ordinary-step settings and clocks")
    check(
        int(archive["itt"]) == int(original_archive["itt"]) + 1
        and float(archive["time"]) == float(original_archive["time"]) + settings["dt_tracer"],
        "the signed eddy step starts from the accepted first native state",
    )
    outgoing = ocean.prepared.replace_variables(
        ocean.initial, **{key: jnp.asarray(archive[key]) for key in ocean.initial.variables.fields() if key in archive}
    )
    parameters = {
        key.removeprefix("parameter_"): jnp.asarray(value)
        for key, value in original_archive.items()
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
    failure = json.loads(checked(SPEC["retained_systems"]).read_text())
    discriminator = json.loads(checked(SPEC["precision_decision"]).read_text())
    check(discriminator["verified"] and failure["native_steps"] == 1, "the independently diagnosed signed eddy system")
    with np.load(checked(failure["boundaries"]), allow_pickle=False) as f:
        original_system = {
            name.removeprefix("eddy_system_ordinary_"): f[name]
            for name in f.files
            if name.startswith("eddy_system_ordinary_")
        }

    clocks = {"ordinary": settings["dt_tracer"], "paired": settings["dt_mom"]}
    delta = original_system["delta"].astype(L)
    width = original_system["width"].astype(L)
    tau = int(archive["tau"])
    old = np.stack([archive["eke"][x, y, :, tau] for x, y in pair]).astype(L)
    old_low = np.stack([archive["eke_low"][x, y, :, tau] for x, y in pair]).astype(L)
    check(
        np.any(old_low != 0) and np.all(old + old_low >= 0),
        "the second implicit donor uses the retained lower-order entering stock",
    )
    rhs = old + old_low + L(settings["dt_tracer"]) * original_system["forcing"].astype(L)
    loss = original_system["coefficient"].astype(L)
    bottoms = [int(archive["kbot"][cell]) - 1 for cell in pair]

    def solve_increments(i, clock):
        k = bottoms[i]
        D, w, c, source = (field[i, k:] for field in (delta, width, loss, rhs))
        lo = -np.pad(D[:-1], (1, 0)) / w
        hi = -np.pad(D[:-1], (0, 1)) / w
        pivots = 1 - lo - hi + L(clock) * c
        load = source.copy()
        for j in range(1, len(D)):
            factor = lo[j] / pivots[j - 1]
            pivots[j] -= factor * hi[j - 1]
            load[j] -= factor * load[j - 1]
        assert np.all(pivots > 0)
        solution = load / pivots
        for j in range(len(D) - 2, -1, -1):
            solution[j] -= hi[j] * solution[j + 1] / pivots[j]
        high = solution.astype(float)
        low = (solution - high.astype(L)).astype(float)
        return high, low

    payload = {phase: [solve_increments(i, clock) for i in range(len(pair))] for phase, clock in clocks.items()}

    def raw_inputs(phase, **fields):
        observe(
            "eddy_system_" + phase,
            **{key: jnp.stack(tuple(field[x - 2, y - 2] for x, y in pair)) for key, field in fields.items()},
        )

    def with_transport(high, low, index, increment):
        saved_high = high[index]
        summed = saved_high + increment
        remainder = summed - saved_high
        correction = (saved_high - (summed - remainder)) + (increment - remainder)
        return high.at[index].set(summed), low.at[index].set(low[index] + correction)

    class KeepEddyTransport(ast.NodeTransformer):
        def visit_Assign(self, node):
            if len(node.targets) != 1 or ast.unparse(node.targets[0]) != "vs.eke":
                return node
            call = node.value
            if not isinstance(call, ast.Call) or ast.unparse(call.func) != "update_add":
                return node
            field, index, increment = call.args
            node.targets[0] = ast.Tuple(
                elts=[node.targets[0], ast.Name(id="eke_low", ctx=ast.Store())], ctx=ast.Store()
            )
            node.value = ast.Call(
                func=ast.Name(id="with_transport", ctx=ast.Load()),
                args=[field, ast.Name(id="eke_low", ctx=ast.Load()), index, increment],
                keywords=[],
            )
            return node

    def with_compensated_stock(phase, expression):
        anchor = "    sol = utilities.solve_implicit(a_tri, b_tri, c_tri, d_tri, water_mask, b_edge=b_tri_edge, edge_mask=edge_mask)"
        assert expression.count(anchor) == 1
        expression = expression.replace(
            anchor,
            anchor
            + f"""
    raw_inputs({phase!r}, rhs=d_tri, width=interior_width, delta=delta, coefficient=c_int[2:-2,2:-2], forcing=forc[2:-2,2:-2])
    eke_low = npx.zeros_like(vs.eke)
    for i, (x, y) in enumerate(coords):
        k = wet_bottoms[i]
        high, low = payload[i]
        sol = update(sol, at[x-2, y-2, k:], high)
        eke_low = update(eke_low, at[x, y, k:, vs.taup1], low)
""",
        )
        line = "    vs.eke_diss_iw = c_int * vs.eke[:, :, :, vs.taup1]"
        assert expression.count(line) == 1
        expression = expression.replace(line, line + " + c_int * eke_low[..., vs.taup1]")
        expression = expression.replace(
            "return KernelOutput(eke=vs.eke,",
            "return KernelOutput(eke=vs.eke, eke_low=eke_low,",
        )
        tree = KeepEddyTransport().visit(ast.parse("@veros_kernel\n" + expression))
        scope = dict(
            vars(eke),
            raw_inputs=raw_inputs,
            with_transport=with_transport,
            coords=pair,
            wet_bottoms=bottoms,
            payload=payload[phase],
        )
        exec(compile(ast.fix_missing_locations(tree), str(kernel_path), "exec"), scope)
        return scope["integrate_eke_kernel"]

    ordinary_eddy = with_compensated_stock("ordinary", ast.get_source_segment(kernel_text, target))
    paired_eddy = with_compensated_stock("paired", replacement)

    def read_friction(state):
        vs = state.variables
        observe("friction_open", velocity=face_extract(vs.u[..., vs.tau], vs.v[..., vs.tau]), viscosity=vs.kappaM)
        result = native_friction(state)
        observe(
            "friction_close",
            velocity=face_extract(result.u[..., vs.taup1], result.v[..., vs.taup1]),
            tendency=face_extract(result.du_mix, result.dv_mix),
            credit=extract(result.K_diss_v),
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
        result = native_tracers(state)
        observe("tracer_close", T=extract(result.temp[..., vs.taup1]), S=extract(result.salt[..., vs.taup1]))
        return result

    def read_eke(state):
        vs = state.variables
        ordinary = ordinary_eddy(state)
        evolved = paired_eddy(state)
        selection = jnp.zeros_like(vs.kbot, dtype=bool)
        for x, y in pair:
            selection = selection.at[x, y].set(True)
        patch = jnp.where(selection[..., None], evolved.eke[..., vs.taup1], ordinary.eke[..., vs.taup1])
        result = ordinary._replace(
            eke=ordinary.eke.at[..., vs.taup1].set(patch),
            eke_low=jnp.where(selection[..., None, None], evolved.eke_low, ordinary.eke_low),
            eke_diss_iw=jnp.where(selection[..., None], evolved.eke_diss_iw, ordinary.eke_diss_iw),
        )
        observe(
            "eddy_stock_comparison",
            prior=extract(vs.eke[..., vs.tau]),
            ordinary=extract(ordinary.eke[..., vs.taup1]),
            ordinary_low=extract(ordinary.eke_low[..., vs.taup1]),
            paired_low=extract(result.eke_low[..., vs.taup1]),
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

    def read_tke(state):
        vs = state.variables
        rates = (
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
            **{name: extract(getattr(vs, name)) for name in rates},
            energy=extract(vs.tke[..., vs.tau]),
            prior_advection=extract(vs.dtke[..., vs.taum1]),
        )
        result = native_tke(state)
        observe(
            "TKE_close",
            energy=extract(result.tke[..., vs.taup1]),
            dissipation=extract(result.tke_diss),
            surface_correction=extract(result.tke_surf_corr),
            advection=extract(result.dtke[..., vs.tau]),
        )
        return result

    import ctypes
    import gc

    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    report["stage"] = "ordinary Veros step"
    save()
    friction.implicit_vert_friction = read_friction
    thermodynamics.vertmix_tempsalt = read_tracers
    eke.integrate_eke_kernel = read_eke
    tke.integrate_tke_kernel = read_tke
    try:
        incoming, _ = ocean.prepared.step(outgoing, parameters=parameters)
        jax.block_until_ready(incoming)
        jax.effects_barrier()
    finally:
        friction.implicit_vert_friction = native_friction
        thermodynamics.vertmix_tempsalt = native_tracers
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
            "friction_close",
            "tracer_open",
            "tracer_close",
            "eddy_system_ordinary",
            "eddy_system_paired",
            "eddy_stock_comparison",
            "new_eddy_transfer",
            "TKE_open",
            "TKE_close",
        ],
        "full native sequence observed exactly once",
    )

    capture_file = OUT / "ordinary-step-boundaries.npz"
    np.savez_compressed(
        capture_file, **{k + "_" + field: v for k, values in captures.items() for field, v in values.items()}
    )
    report["boundaries"] = ref(capture_file)
    report["stage"] = "independent native boundary balances"
    save()
    for branch in ("ordinary", "paired"):
        fields = captures["eddy_system_" + branch]
        check(
            all(np.array_equal(value, original_system[name]) for name, value in fields.items()),
            "the physical coefficients match the inputs to the retained compensated solve",
        )
    accepted = incoming.variables
    check(
        np.array_equal(
            np.asarray(extract(accepted.eke[..., accepted.tau])), captures["eddy_stock_comparison"]["paired"]
        )
        and np.array_equal(
            np.asarray(extract(accepted.eke_low[..., accepted.tau])), captures["eddy_stock_comparison"]["paired_low"]
        ),
        "both eddy stock parts survive the live native time rotation",
    )
    old, new = captures["friction_open"], captures["friction_close"]
    after_pressure = captures["tracer_open"]["momentum"]
    dt, tr, rho = (L(settings[k]) for k in ("dt_mom", "dt_tracer", "rho_0"))
    h, d = (archive[k].astype(L) for k in ("dzt", "dzw"))
    w = d.copy()
    w[-1] /= 2
    assigned = np.zeros(2, dtype=L)
    measured_faces = {}
    for face, (axis, x, y), before, after, tendency, boundary in zip(
        range(len(faces)), faces, old["velocity"], new["velocity"], new["tendency"], after_pressure, strict=True
    ):
        wet = archive["mask" + axis.upper()][x, y]
        if not np.any(wet):
            continue
        cut = int(np.flatnonzero(wet)[0])
        before, after, tendency, boundary = (a[wet].astype(L) for a in (before, after, tendency, boundary))
        measure = rho * L(archive[f"area_{axis}"][x, y])
        owners = ((x, y), (x + 1, y) if axis == "u" else (x, y + 1))
        v = old["viscosity"].astype(L)
        viscosity = (v[owners[0]] + v[owners[1]])[cut:-1] / 2
        kres = np.sum(h[wet] * (before - after) * (before + after) / 2) * measure
        old_shear = np.diff(before) / d[cut:-1]
        new_shear = np.diff(after) / d[cut:-1]
        via_flux = dt * measure * np.sum(d[cut:-1] * viscosity * new_shear * (old_shear + new_shear) / 2)
        check(
            abs(via_flux - kres) <= L(".01"), "independent midpoint and resolved kinetic work on " + axis + str((x, y))
        )
        check(
            np.max(abs(before + dt * tendency - after)) <= 500 * EPS * np.max(abs(before) + abs(after)),
            "the measured friction tendency reconstructs the isolated velocity",
        )
        for i, c in enumerate(pair):
            if c in owners:
                assigned[i] += kres / 2
        measured_faces[axis + f"-{x}-{y}"] = dict(
            resolved_loss_J=float(kres), maximum_pressure_and_other_velocity_change=float(np.max(abs(boundary - after)))
        )
    report["faces"] = measured_faces
    check(
        len(measured_faces) == 5
        and any(x["maximum_pressure_and_other_velocity_change"] > 1e-8 for x in measured_faces.values()),
        "ordinary pressure and other momentum terms are active after friction",
    )

    original = captures["tracer_open"]
    result = captures["tracer_close"]
    opening = captures["TKE_open"]
    closed = captures["TKE_close"]
    increment = captures["new_eddy_transfer"]
    pool = []
    for i, (x, y) in enumerate(pair):
        mask = archive["maskT"][x, y]
        area = L(archive["area_t"][x, y])
        balance = {}
        for key, full_key in (("T", "temp"), ("S", "salt")):
            src = tr * L(original["surface_" + key][i])
            before, after = (f[key][i, mask].astype(L) for f in (original, result))
            extracted = archive[full_key][x, y, mask, int(archive["tau"])].astype(L)
            inventory = np.dot(h[mask], after - before)
            bound = 500 * EPS * np.dot(h[mask], abs(after) + abs(before))
            check(abs(inventory - src) <= bound, "independent tracer boundary inventory " + key + str(i))
            balance[key] = dict(
                maximum_prevertical_change=float(np.max(abs(before - extracted))),
                surface_inventory=float(src),
                mixing_inventory_residual=float(inventory - src),
            )
        mask_w = archive["maskW"][x, y]
        weights = rho * area * w[mask_w]
        tke_work = lambda name: dt * np.dot(weights, opening[name][i, mask_w].astype(L))
        component = {
            key: tke_work(key)
            for key in (
                "K_diss_v",
                "P_diss_v",
                "P_diss_adv",
                "P_diss_nonlin",
                "K_diss_bot",
                "eke_diss_iw",
                "eke_diss_tke",
            )
        }
        check(
            np.array_equal(opening["eke_diss_iw"][i], increment["iw"][i])
            and np.array_equal(opening["eke_diss_tke"][i], increment["tke"][i])
            and np.array_equal(opening["K_diss_v"][i], new["credit"][i]),
            "live native eddy transfer and friction credit reach turbulence once",
        )
        surface = rho * area * dt * (L(opening["forc_tke_surface"][i]) + L(closed["surface_correction"][i]))
        heat = dt * np.dot(weights, closed["dissipation"][i, mask_w].astype(L))
        alpha = L(settings["AB_eps"])
        adv = tr * np.dot(
            weights,
            (L("1.5") + alpha) * closed["advection"][i, mask_w].astype(L)
            - (L(".5") + alpha) * opening["prior_advection"][i, mask_w].astype(L),
        )
        stock = np.dot(weights, closed["energy"][i, mask_w].astype(L) - opening["energy"][i, mask_w].astype(L))
        forcing = component["K_diss_v"] - component["P_diss_v"] - component["P_diss_adv"] - component["P_diss_nonlin"]
        forcing += component["K_diss_bot"] + component["eke_diss_iw"] + component["eke_diss_tke"]
        reconstructed = forcing + surface - heat + adv
        check(
            abs(stock - reconstructed) <= L(".01"),
            "independent native local turbulence energy at original work precision",
        )
        pool.append(
            dict(
                cell=[x, y],
                tracers=balance,
                resolved_vertical_kinetic_loss_J=float(assigned[i]),
                named_turbulence_sources_J={k: float(v) for k, v in component.items()},
                TKE_surface_work_J=float(surface),
                TKE_advective_energy_J=float(adv),
                TKE_heat_loss_J=float(heat),
                TKE_stock_discrepancy_J=float(stock - reconstructed),
            )
        )
    report["columns"] = pool
    account = captures["eddy_stock_comparison"]
    check(account["exterior_equal"], "every exterior eddy state remains identical")
    exchange = []
    for i, (x, y) in enumerate(pair):
        mask = archive["maskW"][x, y]
        weights = rho * L(archive["area_t"][x, y]) * w[mask]
        old_rate = account["ordinary_rate"][i, mask].astype(L)
        new_rate = account["active_rate"][i, mask].astype(L)
        deposit = dt * np.dot(weights, new_rate)
        stored = np.dot(
            weights,
            (account["paired"][i, mask].astype(L) - account["ordinary"][i, mask].astype(L))
            + (account["paired_low"][i, mask].astype(L) - account["ordinary_low"][i, mask].astype(L)),
        )
        donor_debit = tr * np.dot(weights, old_rate) - stored
        observed_credit = L(pool[i]["named_turbulence_sources_J"]["eke_diss_iw"])
        check(np.all(account["paired"][i, mask] >= 0) and np.all(new_rate >= 0), "finite donor remains nonnegative")
        check(
            abs(donor_debit - deposit) <= L(".01") and abs(donor_debit - observed_credit) <= L(".01"),
            "same physical donor debit and receiver credit at the original precision",
        )
        check(
            np.array_equal(account["active_rate"][i], opening["eke_diss_iw"][i]),
            "native turbulence consumes the explicitly paired rate once",
        )
        exchange.append(
            dict(
                cell=[x, y],
                turbulence_credit_J=float(observed_credit),
                independently_inferred_donor_debit_J=float(donor_debit),
                paired_stock_error_J=float(donor_debit - observed_credit),
            )
        )
    report["paired_eddy_exchange"] = exchange

    check(
        any(abs(c["TKE_surface_work_J"]) > 0.01 and abs(c["TKE_advective_energy_J"]) > 0.01 for c in pool),
        "turbulence surface work and transport require an explicit retained contribution",
    )
    check(
        any(
            abs(x["named_turbulence_sources_J"]["K_diss_v"] - x["resolved_vertical_kinetic_loss_J"]) > 0.01
            for x in pool
        ),
        "the legacy credit cannot be added to the measured kinetic loss",
    )
    report.update(
        status="verified",
        stage="complete",
        paired_eddy_exchange_verified=True,
        compensated_second_signed_eddy_verified=True,
        scope="At the second controlled opening, the local physical implicit eddy equation consumes the accepted two-part incoming donor. Before the original on-clock turbulence debit, the live model retains the new two-part stock through its measured native transport and time rotation. This is a boundary preview with ordinary tracer and turbulence mixing. Low-part feedback on transport and the second corrected Veros step remain separate.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "native_steps", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
