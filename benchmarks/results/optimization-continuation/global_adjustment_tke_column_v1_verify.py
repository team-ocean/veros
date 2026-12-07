"""Reconstruct the archived TKE column matrix and its separate RHS contributions."""

import json
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-tke-column-v1"
TOLERANCE = 1e-14


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=TOLERANCE)


def column(data, i, settings):
    wet = data["water"][i].astype(bool)
    levels = np.flatnonzero(wet)
    assert np.array_equal(levels, np.arange(levels[0], wet.size))
    assert np.array_equal(np.flatnonzero(data["edge"][i]), levels[:1])
    width = data["width"][i, wet]
    assert (width > 0).all()
    dt = settings["dt_mom"]
    kappa = data["kappaM"][i, wet]
    link = (dt * settings["alpha_tke"] * (kappa[:-1] + kappa[1:]) / 2 / data["dzt"][levels[1:]])
    damping = dt * settings["c_eps"] * data["sqrttke"][i, wet] / data["mxl"][i, wet]
    assert (link >= 0).all() and (damping >= 0).all()
    diagonal = 1 + damping
    diagonal[:-1] += link / width[:-1]
    diagonal[1:] += link / width[1:]
    upper, lower = -link / width[:-1], -link / width[1:]
    operator = np.diag(diagonal) + np.diag(upper, 1) + np.diag(lower, -1)
    native_diagonal = np.where(data["edge"][i], data["b_edge"][i], data["b"][i])[wet]
    close(diagonal, native_diagonal)
    close(upper, data["c"][i, levels[:-1]])
    close(lower, data["a"][i, levels[1:]])
    assert np.all(np.linalg.inv(operator) >= 0)

    raw = dict(K_diss_v=1, P_diss_v=-1, P_diss_adv=-1, eke_diss_tke=1, eke_diss_iw=1, K_diss_bot=1)
    if not settings["enable_store_cabbeling_heat"]:
        raw["P_diss_nonlin"] = -1
    assert settings["enable_eke"] and not settings["enable_idemix"]
    normalized = {name: sign * data[name][i, wet] * data["nominal_width"][i, wet] / width for name, sign in raw.items()}
    forcing = sum(normalized.values())
    close(forcing, data["forcing"][i, wet])
    terms = {name: dt * value for name, value in normalized.items()}
    incoming = data["input_tke"][i, wet]
    surface = np.zeros_like(incoming)
    surface[-1] = dt * data["surface_forcing"][i] / width[-1]
    rhs = incoming + surface + sum(terms.values())
    close(rhs, data["rhs"][i, wet])
    native = data["solution"][i, wet]
    solution = np.linalg.solve(operator, rhs)
    close(solution, native)
    inherited = np.linalg.solve(operator, incoming)
    sourced = np.linalg.solve(operator, sum(terms.values()))
    surf = np.linalg.solve(operator, surface)
    close(inherited + sourced + surf, native)
    split = {name: np.linalg.solve(operator, term) for name, term in terms.items()}
    close(sum(split.values()), sourced)
    nonnegative_rhs_result = np.linalg.solve(operator, np.maximum(incoming, 0) + surface + sum(terms.values()))
    # With closed top and bottom diffusive fluxes, only RHS sources and damping
    # change the volume-integrated column during this implicit stage.
    lhs = float(np.sum(width * (solution - incoming)))
    rhs_budget = float(np.sum(width * (surface + sum(terms.values()) - damping * solution)))
    close(lhs, rhs_budget)
    return dict(levels=levels, occupied_W_thickness_m=width, incoming_tke_m2_per_s2=incoming,
        solution_m2_per_s2=solution, inherited_m2_per_s2=inherited, combined_volume_sources_m2_per_s2=sourced,
        surface_flux_response_m2_per_s2=surf, individual_volume_source_responses_m2_per_s2=split,
        result_if_only_incoming_TKE_is_clipped_m2_per_s2=nonnegative_rhs_result,
        signed_volume_budget_error_m3_per_s2=lhs-rhs_budget, implicit_matrix_condition_number=float(np.linalg.cond(operator)))


def histories(prep, locations, shape):
    layout = next(item for item in prep["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json")
    rows = json.loads(checked(layout).read_text())["fields"]
    boundaries = np.r_[0, np.cumsum([item["coordinates"] for item in rows])]
    indexes = {field["field"]: (slice(boundaries[i], boundaries[i+1]), field["physical_scale"]) for i, field in enumerate(rows)}

    def field(vector, name):
        extent, scale = indexes[name]
        return vector[extent].reshape(*shape, 3) * scale

    history = []
    iteration_origin = None
    for sample in prep["samples"]:
        with np.load(checked(sample["packed_state"]), allow_pickle=False) as data:
            state = data["state"]
            values = field(state, "tke")
            history.append([float(values[x, y, level, 0]) for x, y, level in locations])
            if sample["iteration"] == prep["samples"][-1]["iteration"]:
                mapped = data["value"]
                iteration_origin = (field(state, "tke"), field(state, "dtke"), field(mapped, "tke"), field(mapped, "dtke"))
    series = np.asarray(history)
    assert np.all(series[:, 0] < 0)
    return series, iteration_origin


def to_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def main():
    began = time.monotonic()
    report_ref = ref(ROOT / PREFIX / "native.json")
    guard_ref = ref(ROOT / (PREFIX + "-guard.json"))
    report = json.loads(checked(report_ref).read_text())
    guard = json.loads(checked(guard_ref).read_text())
    spec = json.loads(checked(report["specification"]).read_text())
    assert report["status"] == "measured" and report["packed_map_bitwise"]
    assert report["ordinary_steps"] == 1 and report["AD_calls"] == 0
    assert report["override"]["restored_AST_identical"]
    previous = json.loads(checked(spec["prior_transport"]).read_text())
    previous_spec = json.loads(checked(previous["specification"]).read_text())
    preparation = json.loads(checked(previous_spec["preparation"]).read_text())
    settings = report["settings"]
    with np.load(checked(report["payload"]), allow_pickle=False) as native:
        data = {key: native[key] for key in native.files}
    level = report["focal_level"]
    locations = [(x, y, level) for x, y in report["columns"]]
    history, origin = histories(preparation, locations, (90, 40, 15))
    incoming, previous, mapped, tendencies = origin
    rows = {}
    for i, label in enumerate(("focal", "comparison")):
        x, y, k = locations[i]
        outcome = column(data, i, settings)
        levels = outcome["levels"]
        original = incoming[x, y, levels, 0]
        close(original, outcome["incoming_tke_m2_per_s2"])
        delta = settings["dt_tracer"] * (
            (1.5 + settings["AB_eps"]) * tendencies[x, y, levels, 1] -
            (0.5 + settings["AB_eps"]) * previous[x, y, levels, 1])
        pre_advection = mapped[x, y, levels, 0] - delta
        clamped = outcome["solution_m2_per_s2"].copy()
        clamped[-1] = max(clamped[-1], 0)
        close(pre_advection, clamped)
        (anchor,) = np.flatnonzero(levels == k)
        rows[label] = dict(horizontal_owned_index=[x, y], focal_level=k,
            selected_level={name: float(profile[anchor]) for name, profile in outcome.items()
                if isinstance(profile, np.ndarray) and profile.shape == levels.shape and name != "levels"},
            archived_input_histories_m2_per_s2=history[:, i], column=outcome)

    result = dict(status="verified_archived_implicit_tke_column_partition", columns=rows, packed_map_replay_bitwise=True,
        original_root_accepted=False, original_physical_gate_passed=False, report=report_ref, resource_guard=guard_ref,
        ordinary_steps=1, AD_calls=0, optimization_calls=0, producer=ref(__file__),
        guarded_seconds=guard["resource_budget"]["seconds"], host_seconds=time.monotonic()-began)
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(result, stream, indent=2, default=to_json)
        stream.write("\n")


if __name__ == "__main__":
    main()
