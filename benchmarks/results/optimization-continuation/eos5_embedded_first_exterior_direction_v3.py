"""Differentiate the native outside-column turbulence update from shared face work."""

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

import numpy as np

os.environ["JAX_PLATFORMS"] = "cpu"
B = Path(__file__).resolve().parent
STEM = "eos5-embedded-first-exterior-direction-v3"
SP = B / f"{STEM}-specification.json"
OUT = B / f"{STEM}-cpu"
OUT.mkdir()
L = np.longdouble
begin = perf_counter()
report = dict(status="running", stage="inputs", checks=[], physical_roots=0, full_coupled_products=0)
SIDE_CELLS = ((29, 5), (30, 5))


def reference(path):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def checked(item):
    path = Path(item["path"])
    assert item == reference(path), path
    return path


def finite_difference(samples, radius):
    return (samples[radius].astype(L) - samples["-" + radius].astype(L)) / 2


def signed_work_check(observed, predicted, weights, name):
    error = np.dot(weights, abs(observed - predicted))
    effect = np.dot(weights, abs(observed))
    check(error <= L(".01") + L(".002") * effect, name)
    return {"error_J": float(error), "observed_absolute_work_J": float(effect)}


def exterior_solve(cell, i, opening, state, rate, explicit, settings):
    x, y = cell
    wet = slice(int(state["kbot"][x, y]) - 1, None)
    h = state["dzt"][wet]
    width = state["dzw"][wet].copy()
    width[-1] /= 2
    density = settings["rho_0"]
    weights = L(density) * L(state["area_t"][x, y]) * width.astype(L)
    dt = settings["dt_mom"]

    def saved(name):
        return opening["TKE_open_" + name][i, wet]

    def exact(values):
        return [mp.mpf(float(x)) for x in values]

    with mp.workdps(70):
        # Outside the two prepared columns the incoming TKE and native
        # viscosity are fixed. Only the shared friction credit changes.
        size = len(width)
        depths = exact(width)
        mu = exact(opening["friction_open_viscosity"][x, y, wet])
        damping = [
            mp.mpf(settings["c_eps"]) * a / b
            for a, b in zip(exact(state["sqrttke"][x, y, wet]), exact(state["mxl"][x, y, wet]), strict=True)
        ]
        matrix = mp.eye(size)
        for j, value in enumerate(damping):
            matrix[j, j] += dt * value
        for j, spacing in enumerate(exact(h[1:])):
            flux = dt * settings["alpha_tke"] * (mu[j] + mu[j + 1]) / (2 * spacing)
            matrix[j, j] += flux / depths[j]
            matrix[j, j + 1] -= flux / depths[j]
            matrix[j + 1, j] -= flux / depths[j + 1]
            matrix[j + 1, j + 1] += flux / depths[j + 1]
        source = [sum(parts) for parts in zip(
            exact(saved("K_diss_v")), [-v for v in exact(saved("P_diss_v"))],
            [-v for v in exact(saved("P_diss_adv"))], exact(saved("K_diss_bot")),
            exact(saved("eke_diss_iw")), exact(saved("eke_diss_tke")), strict=True,
        )]
        if not settings["enable_store_cabbeling_heat"]:
            source = [a - b for a, b in zip(source, exact(saved("P_diss_nonlin")), strict=True)]
        rhs = mp.matrix([a + dt * b for a, b in zip(exact(saved("energy")), source, strict=True)])
        rhs[size - 1] += dt * mp.mpf(float(opening["TKE_open_forc_tke_surface"][i])) / depths[-1]
        base = mp.lu_solve(matrix, rhs)
        stock_direction = mp.lu_solve(matrix, mp.matrix([dt * a for a in exact(rate[wet])]))
        check(base[size - 1] != 0 or stock_direction[size - 1] == 0, f"differentiable native surface clamp at {cell}")
        if base[size - 1] < 0:
            base[size - 1] = stock_direction[size - 1] = 0
        previous = opening["TKE_open_prior_advection"][i, wet].astype(L)
        current = opening["TKE_close_advection"][i, wet].astype(L)
        tr = L(settings["dt_tracer"])
        alpha = L(settings["AB_eps"])
        advection = tr * ((L("1.5") + alpha) * current - (L(".5") + alpha) * previous)
        stock = np.asarray([L(str(value)) for value in base]) + advection
        direction = np.asarray([L(str(value)) for value in stock_direction]) + explicit[x, y, wet]
        error = np.dot(weights, abs(stock - opening["TKE_close_energy"][i, wet].astype(L)))
        check(error <= L(".01"), f"original native turbulence opening and carry at {cell}")
        return wet, weights, direction, float(error)


def run():
    # Reuse the verified setup, forward roots, and independent original
    # control directions. The shadow module adds face work output only.
    definition = json.loads(SP.read_text())
    checked(definition["exterior_native_equations"])
    source = checked(definition["replay_producer"])
    code = ast.parse(source.read_text(), str(source))
    trial = next(node for node in code.body if isinstance(node, ast.Try))
    setup = [node for node in code.body if isinstance(node, ast.FunctionDef)]
    stop = next(i for i, node in enumerate(trial.body) if ast.unparse(node).startswith("arithmetic = "))
    scope = globals()
    exec(compile(ast.Module(body=setup + trial.body[:stop], type_ignores=[]), str(source), "exec"), scope)
    return dict(scope)


try:
    scope = run()
    definition = scope["definition"]
    settings = scope["settings"]
    dt = scope["dt"]
    check(not settings["enable_partial_cells"] and not settings["enable_tke_positive_diffusion"]
          and not settings["enable_tke_hor_diffusion"] and not settings["enable_idemix"],
          "admitted exterior native TKE branch")
    import jax
    import mpmath as mp

    report["stage"] = "differentiate shared face work"
    save()
    jax.clear_caches()
    product = scope["tangent_module"].solve_prospective_tangent(
        scope["columns"], scope["faces"], settings, dt, scope["tr"], scope["step"],
        column=scope["independent_eddy"], velocity=tuple(np.zeros_like(face.velocity) for face in scope["faces"]),
    )
    report["full_coupled_products"] = 1
    parent = load(definition["first_verified_direction"])
    retained = arrays(parent["first_corrected_direction"])
    for side, column in zip(("west", "east"), product["columns"], strict=True):
        check(all(np.array_equal(getattr(column, key), retained[f"{side}_{key}"]) for key in (
            "high", "low", "energy", "stratification", "preceding_shear", "eddy_energy", "eddy_loss_rate"
        )), f"unchanged independent {side} derivative")
    for i, velocity in enumerate(product["velocity"]):
        check(np.array_equal(velocity, retained[f"velocity_{i}"]), f"unchanged shared-face direction {i}")

    report["stage"] = "reconstruct and differentiate native outside-column turbulence"
    save()
    samples = {}
    for beta, item in definition["native_runs"].items():
        live = load(item)
        check(live["first_common_native_correction_verified"] and live["status"] == "verified",
              f"verified live first-step source at {beta}")
        samples[beta] = arrays(live["boundaries"])
    current = samples["0"]
    zero_live = load(definition["native_runs"]["0"])
    state = arrays(zero_live["completed_state"])
    explicit = arrays(definition["first_transport"])["first_turbulence_transport_direction"].astype(L)
    baseline_pair = scope["baseline"]
    owners = [tuple(map(int, cell)) for cell in arrays(baseline_pair["owner_work"])["cells"]]
    owner_direction = {xy: np.zeros_like(state["dzw"], dtype=L) for xy in owners}
    for face, (axis, x, y), power in zip(
        scope["faces"], scope["scope"]["order"], product["face_work_rate"], strict=True
    ):
        n = len(power)
        for cell in ((x, y), (x + 1, y) if axis == "u" else (x, y + 1)):
            share = L(face.area) / (2 * L(state["area_t"][cell]))
            owner_direction[cell][-n - 1:-1] += share * power

    face_snapshot = OUT / "first-face-work-derivative.npz"
    np.savez_compressed(
        face_snapshot, owners=owners, owner_rate=np.stack([owner_direction[cell] for cell in owners]),
        **{f"face_{i}": rate for i, rate in enumerate(product["face_work_rate"])},
    )
    report["shared_face_direction"] = reference(face_snapshot)
    save()
    result_fields = dict(
        shared_friction_work_rate=np.stack([owner_direction[cell] for cell in owners]),
        shared_friction_owners=np.asarray(owners),
        first_rotated_turbulence_direction=explicit.copy(),
    )
    comparisons = {}
    for i, cell in enumerate(owners):
        if cell in SIDE_CELLS:
            continue
        wet, weights, direction, baseline_error = exterior_solve(cell, i, current, state, owner_direction[cell],
                                                                explicit, settings)
        x, y = cell
        result_fields["first_rotated_turbulence_direction"][x, y, wet] = direction
        report_cell = {"baseline_work_error_J": baseline_error, "scales": {}}
        invariant = (
            "P_diss_adv", "P_diss_nonlin", "P_diss_v", "K_diss_bot", "eke_diss_iw", "eke_diss_tke", "energy",
            "forc_tke_surface", "prior_advection",
        )
        check(all(np.array_equal(sample["TKE_open_" + key][i], current["TKE_open_" + key][i])
                  for sample in samples.values() for key in invariant), f"fixed other native energy sources at {cell}")
        check(all((sample["TKE_close_surface_correction"][i] == 0) == (current["TKE_close_surface_correction"][i] == 0)
                  for sample in samples.values()), f"same native surface branch at {cell}")
        for radius in ("0.001", "0.0003"):
            f = {beta: sample["TKE_open_K_diss_v"][i, wet] for beta, sample in samples.items()}
            t = {beta: sample["TKE_close_energy"][i, wet] for beta, sample in samples.items()}
            report_cell["scales"][radius] = dict(
                shared_friction=signed_work_check(finite_difference(f, radius) * L(dt),
                                                L(radius) * owner_direction[cell][wet] * L(dt), weights,
                                                f"retained shared friction direction at {cell} and {radius}"),
                turbulence=signed_work_check(finite_difference(t, radius), L(radius) * direction, weights,
                                            f"retained outside-column turbulence direction at {cell} and {radius}"),
            )
        comparisons[str(cell)] = report_cell
    for side, (x, y) in zip(("west", "east"), SIDE_CELLS, strict=True):
        wet = state["maskW"][x, y]
        result_fields["first_rotated_turbulence_direction"][x, y, wet] += retained[f"{side}_energy"]
    path = OUT / "first-rotated-turbulence-direction.npz"
    np.savez_compressed(path, **result_fields)
    report.update(
        status="verified",
        stage="complete",
        first_exterior_turbulence_direction_verified=True,
        two_step_mixing_tangent_accepted=False,
        comparisons=comparisons,
        rotated_turbulence_direction=reference(path),
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(specification=reference(SP), producer=reference(__file__))
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({name: report.get(name) for name in ("status", "stage", "error", "comparisons")}), flush=True)
if report["status"] != "verified":
    raise SystemExit(1)
