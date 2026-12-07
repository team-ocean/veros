"""Differentiate the measured second-step eddy supply and explicit turbulence work."""

import ast
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-second-energy-direction-v1"
SP = B / f"{STEM}-specification.json"
OUT = B / f"{STEM}-cpu"
OUT.mkdir()
L = np.longdouble
started = perf_counter()
report = dict(status="running", stage="admission", checks=[], native_steps=0, transport_products=0)


def ref(path):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=str(path), sha256=digest)


def checked(item):
    path = Path(item["path"])
    assert item == ref(path), path
    return path


def load(item):
    return json.loads(checked(item).read_text())


def arrays(item):
    with np.load(checked(item), allow_pickle=False) as saved:
        return dict(saved)


def save():
    report["seconds"] = perf_counter() - started
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(value, name):
    report["checks"].append(dict(name=name, passed=bool(value)))
    save()
    assert value, name


def open_setup(record, definition):
    path = checked(record)
    module = ast.parse(path.read_text(), str(path))
    function = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "open_setup")
    namespace = dict(globals())
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["open_setup"](definition)


def explicit_transport(scope, original, first, motion):
    jax, jnp = (scope[key] for key in ("jax", "jnp"))
    from veros.core.advection import adv_flux_superbee_wgrid, calculate_velocity_on_wgrid_kernel

    ocean = scope["ocean"]
    values = ocean.prepared.replace_variables(
        ocean.initial, **{key: jnp.asarray(value) for key, value in original.items()}
    ).variables
    tau = int(original["tau"])
    active = {}
    for name in ("u", "v", "tke", "eke"):
        field = np.zeros_like(original[name])
        field[..., tau] = first[name]
        active[name] = jnp.asarray(field)
    active["K_gm"] = jnp.asarray(motion["K_gm"])

    def evaluate(beta, state_values, directions):
        state = ocean.prepared._make_state(state_values, scope["parameters"])
        with scope["tracing_context"](), state.variables.unlock():
            vs = state.variables
            vs.update({key: getattr(state_values, key) + beta * value for key, value in directions.items()})
            vs.update(calculate_velocity_on_wgrid_kernel(state))
            widths = vs.dzw.at[-1].multiply(0.5)
            zonal_spacing = vs.dxt[2:-2, None, None] * vs.cost[None, 2:-2, None]
            meridional_spacing = (vs.dyt * vs.cost)[None, 2:-2, None]

            def lateral(east, north):
                return ((east[2:-2, 2:-2] - east[1:-3, 2:-2]) / zonal_spacing
                        + (north[2:-2, 2:-2] - north[2:-2, 1:-3]) / meridional_spacing) * vs.maskW[2:-2, 2:-2]

            def advect(field):
                east, north, top = adv_flux_superbee_wgrid(state, field)
                tendency = -jnp.diff(top, axis=-1, prepend=0) / widths
                return tendency.at[2:-2, 2:-2].add(-lateral(east, north))

            old = vs.eke[..., tau]
            east = jnp.zeros_like(old).at[:-1].set(
                0.5 * jnp.maximum(500., vs.K_gm[:-1] + vs.K_gm[1:])
                * (old[1:] - old[:-1]) * vs.maskU[:-1] / (vs.cost[None, :, None] * vs.dxu[:-1, None, None])
            )
            north = jnp.zeros_like(old).at[:, :-1].set(
                0.5 * jnp.maximum(500., vs.K_gm[:, :-1] + vs.K_gm[:, 1:])
                * (old[:, 1:] - old[:, :-1]) * vs.maskV[:, :-1] * vs.cosu[None, :-1, None] / vs.dyu[None, :-1, None]
            )
            return {
                "tke_advection": advect(vs.tke[..., tau]),
                "eke_advection": advect(old),
                "eke_diffusion": jnp.zeros_like(old).at[2:-2, 2:-2].set(lateral(east, north)),
            }

    @jax.jit
    def derive(base, directions):
        dtype = base.temp.dtype
        return jax.jvp(lambda beta: evaluate(beta, base, directions),
                       (jnp.zeros((), dtype=dtype),), (jnp.ones((), dtype=dtype),))

    jax.clear_caches()
    return jax.device_get(derive(values, active))


def eddy_balance(scope, coords, geometry, saved, motions, tracer, seed):
    mp, exact = (scope[key] for key in ("mp", "exact"))
    settings = scope["settings"]
    tau = int(geometry["tau"])
    dt, tr = (exact(settings[name]) for name in ("dt_mom", "dt_tracer"))
    x, y, k, i = coords
    wet = slice(k, None)
    data = {key: list(map(exact, saved["eddy_system_paired_" + key][i, wet]))
            for key in ("delta", "width", "coefficient", "forcing")}
    widths = data["width"]
    mu = motions["kappaM"][x, y, wet]
    dmu_flux = [
        tr * exact(settings["alpha_eke"]) * (exact(a) + exact(b)) / (2 * exact(h))
        for a, b, h in zip(mu[:-1], mu[1:], geometry["dzt"][k + 1:], strict=True)
    ]

    def diffusion(conductance):
        operator = mp.matrix(len(widths))
        for j, value in enumerate(conductance):
            operator[j, j] += value / widths[j]
            operator[j, j + 1] -= value / widths[j]
            operator[j + 1, j] -= value / widths[j + 1]
            operator[j + 1, j + 1] += value / widths[j + 1]
        return operator

    rate_directions = []
    for j, level in enumerate(range(k, len(geometry["dzt"]))):
        s = exact(geometry["sqrteke"][x, y, level])
        ds = exact(motions["sqrteke"][x, y, level])
        length = exact(geometry["eke_len"][x, y, level])
        length_direction = exact(motions["eke_len"][x, y, level])
        rate = exact(settings["eke_c_eps"]) * s / length
        check(abs(rate - data["coefficient"][j]) <= abs(rate) * exact(500 * np.finfo(float).eps),
              f"same native second eddy loss rate {(x, y, level)}")
        rate_directions.append(exact(settings["eke_c_eps"]) * (ds - s * length_direction / length) / length)
    old = [exact(h) + exact(l) for h, l in zip(
        geometry["eke"][x, y, wet, tau], geometry["eke_low"][x, y, wet, tau], strict=True
    )]
    directions_force = motions["K_diss_gm"][x, y, wet] + motions["K_diss_h"][x, y, wet]
    directions_force = directions_force - tracer["P_diss_skew"][x, y, wet]
    if not settings["enable_store_cabbeling_heat"]:
        directions_force = directions_force - tracer["P_diss_hmix"][x, y, wet] - tracer["P_diss_iso"][x, y, wet]
    matrix = mp.eye(len(widths)) + diffusion(data["delta"][:-1])
    matrix_direction = diffusion(dmu_flux)
    for j, (value, direction) in enumerate(zip(data["coefficient"], rate_directions, strict=True)):
        matrix[j, j] += dt * value
        matrix_direction[j, j] += dt * direction
    rhs = mp.matrix([initial + tr * source for initial, source in zip(old, data["forcing"], strict=True)])
    initial_directions = seed["eke"][x, y, wet]
    rhs_direction = mp.matrix([
        exact(initial) + tr * exact(source) for initial, source in zip(initial_directions, directions_force, strict=True)
    ])
    stock = mp.lu_solve(matrix, rhs)
    stock_direction = mp.lu_solve(matrix, rhs_direction - matrix_direction * stock)
    credit = [value * state for value, state in zip(data["coefficient"], stock, strict=True)]
    credit_direction = [a * b + c * d for a, b, c, d in zip(
        data["coefficient"], stock_direction, rate_directions, stock, strict=True
    )]
    return tuple(np.asarray([L(str(value)) for value in row]) for row in (
        stock, stock_direction, credit, credit_direction
    ))


def compare_direction(direction, samples, weights, name):
    outcomes = {}
    for h in ("0.001", "0.0003"):
        measured = (samples[h] - samples["-" + h]) / 2
        expected = np.dot(weights, abs(measured))
        error = np.dot(weights, abs(measured - L(h) * direction))
        bound = L(".01") + L(".002") * expected
        check(error <= bound, f"{name} at {h}")
        outcomes[h] = {"observed_work_J": float(expected), "error_J": float(error)}
    return outcomes


try:
    definition = json.loads(SP.read_text())
    checked(definition["producer"])
    for item in definition["native_sources"]:
        checked(item)
    parent = load(definition["parent"])
    check(parent["second_tracer_direction_verified_with_independent_saved_tendency_replay"]
          and parent["second_advective_energy_direction_verified"], "accepted opening tracer and advective directions")
    scope, baseline = open_setup(definition["opening_setup_producer"], definition)
    settings = scope["settings"]
    check(settings["enable_eke_superbee_advection"] and settings["enable_tke_superbee_advection"]
          and not any(settings[key] for key in ("enable_partial_cells", "enable_tke_hor_diffusion",
                                               "enable_eke_upwind_advection", "enable_tke_upwind_advection")),
          "same native explicit eddy and turbulence scheme")
    geometry = arrays(baseline["native_prethermodynamic_state"])
    first = arrays(load(definition["first_seed"])["directions"])
    motion, tracer = (arrays(parent["direction_archives"][name]) for name in ("momentum", "tracer_and_work"))
    report["stage"] = "original staggered eddy and turbulence transport product"
    save()
    baseline_transport, derivative_transport = explicit_transport(scope, geometry, first, motion)
    report["transport_products"] = 1
    check(all(np.isfinite(direction).all() for direction in derivative_transport.values()), "finite transport directions")
    samples, histories = {}, {}
    for beta, records in definition["controls"].items():
        captured = load(records["eddy"])
        completed = load(records["live"])
        check(captured["compensated_second_signed_eddy_verified"] and completed["two_common_native_steps_verified"],
              f"verified work, clock and rotation at {beta}")
        samples[beta] = arrays(captured["boundaries"])
        with np.load(checked(completed["completed_state"]), allow_pickle=False) as state:
            time_level = int(state["taum1"])
            previous = int(state["taup1"])
            histories[beta] = (state["deke"][..., time_level], state["deke"][..., previous])

    dt, tr = (L(settings[key]) for key in ("dt_mom", "dt_tracer"))
    alpha = L(settings["AB_eps"])
    older = int(geometry["taum1"])
    source = samples["0"]
    report["stage"] = "independent compensated donor solve and signed work comparisons"
    save()
    comparisons, output = {}, {}
    for i, (x, y) in enumerate(scope["pair"]):
        bottom = int(geometry["kbot"][x, y]) - 1
        wet = slice(bottom, None)
        weights = L(settings["rho_0"]) * L(geometry["area_t"][x, y]) * source["eddy_system_paired_width"][i, wet].astype(L)
        select = (x, y, wet)
        side = ("west", "east")[i]
        mp = scope["mp"]
        with mp.workdps(75):
            stock, dstock, credit, dcredit = eddy_balance(scope, (x, y, bottom, i), geometry, source, motion, tracer, first)
        raw_eke = baseline_transport["eke_advection"][select].astype(L)
        raw_tke = baseline_transport["tke_advection"][select].astype(L)
        check(np.dot(weights, abs(dt * (credit - source["eddy_stock_comparison_active_rate"][i, wet]))) <= L(".01"),
              f"original paired debit work {side}")
        check(np.dot(weights, abs(tr * (L("1.5") + alpha) * (raw_tke - source["TKE_close_advection"][i, wet]))) <= L(".01"),
              f"original explicit TKE transport {side}")
        check(np.dot(weights, abs(tr * (L("1.5") + alpha) * (raw_eke - histories["0"][0][select]))) <= L(".01"),
              f"original explicit EKE advection {side}")
        check(all(np.array_equal(pair[1][select], histories["0"][1][select]) for pair in histories.values()),
              f"unchanged preceding EKE advection tendency {side}")
        # EKE advection and horizontal diffusion follow the implicit solve.
        prev_eke = geometry["deke"][x, y, wet, older].astype(L)
        after = stock + tr * (baseline_transport["eke_diffusion"][select].astype(L)
                              + (L("1.5") + alpha) * raw_eke - (L(".5") + alpha) * prev_eke)
        eddy_observed = {
            beta: sample["eddy_stock_comparison_paired"][i, wet].astype(L)
            + sample["eddy_stock_comparison_paired_low"][i, wet].astype(L) for beta, sample in samples.items()
        }
        check(np.dot(weights, abs(after - eddy_observed["0"])) <= L(".01"), f"original compensated EKE stock {side}")
        d_after = dstock + tr * (derivative_transport["eke_diffusion"][select].astype(L)
                                + (L("1.5") + alpha) * derivative_transport["eke_advection"][select].astype(L))
        dtke_transport = tr * ((L("1.5") + alpha) * derivative_transport["tke_advection"][select].astype(L)
                               - (L(".5") + alpha) * first["dtke_previous"][select].astype(L))
        measured_transport = {
            beta: tr * ((L("1.5") + alpha) * sample["TKE_close_advection"][i, wet].astype(L)
                        - (L(".5") + alpha) * sample["TKE_open_prior_advection"][i, wet].astype(L))
            for beta, sample in samples.items()
        }
        measured_credit = {
            beta: dt * sample["eddy_stock_comparison_active_rate"][i, wet].astype(L) for beta, sample in samples.items()
        }
        external = motion["K_diss_bot"][select].astype(L) - tracer["P_diss_adv"][select].astype(L) + dtke_transport / dt
        external[-1] += L(motion["forc_tke_surface"][x, y]) / L(source["eddy_system_paired_width"][i, -1])
        comparisons[side] = dict(
            donor_credit=compare_direction(dt * dcredit, measured_credit, weights, f"actual second eddy credit {side}"),
            compensated_stock=compare_direction(d_after, eddy_observed, weights, f"actual second eddy stock {side}"),
            explicit_turbulence_transport=compare_direction(dtke_transport, measured_transport, weights,
                                                           f"actual second explicit TKE transport {side}"),
        )
        output[f"{side}_eddy_energy"] = d_after + dt * dcredit
        output[f"{side}_eddy_loss_rate"] = dcredit
        output[f"{side}_external_tke_rate"] = external
        output[f"{side}_transport_increment"] = dtke_transport
    path = OUT / "second-energy-supply-directions.npz"
    np.savez_compressed(path, **output)
    report.update(status="verified", stage="complete", comparisons=comparisons, directions=ref(path),
                  second_eddy_and_explicit_turbulence_directions_verified=True,
                  two_step_mixing_tangent_accepted=False)
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(specification=ref(SP), producer=ref(__file__))
    save()
print(json.dumps({key: report.get(key) for key in ("status", "stage", "error", "comparisons")}), flush=True)
if report["status"] != "verified":
    raise SystemExit(1)
