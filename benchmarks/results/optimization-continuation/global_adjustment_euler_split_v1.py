"""Locate the first Euler failure in the split TKE update."""

import json
import time
from pathlib import Path

import numpy as np
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-euler-split-v1"


def load(item):
    return json.loads(checked(item).read_text())


def column_equation(archive, index, settings):
    wet = archive["water"][index]
    input_stock = archive["input_tke"][index][wet]
    raw = archive["sol"][index][wet]
    width = archive["occupied_width"][index][wet]
    scale = settings["dt_mom"] * archive["nominal_width"][index][wet] / width
    sources = {
        key: sign * archive[key][index][wet] * scale
        for key, sign in (
            ("P_diss_v", -1),
            ("P_diss_nonlin", -1),
            ("P_diss_adv", -1),
            ("K_diss_v", 1),
            ("K_diss_bot", 1),
            ("eke_diss_iw", 1),
            ("eke_diss_tke", 1),
        )
    }
    sources["P_diss_v"][-1] = 0
    boundary = np.zeros_like(input_stock)
    boundary[-1] = settings["dt_mom"] * archive["forc_tke_surface"][index] / width[-1]
    sources["surface_wind"] = boundary
    rhs = input_stock + sum(sources.values())
    np.testing.assert_allclose(rhs, archive["rhs"][index][wet], rtol=2e-13, atol=1e-15)
    bottom = archive["edge"][index][wet]
    main = np.where(bottom, archive["b_edge"][index][wet], archive["b"][index][wet])
    matrix = np.diag(main) + np.diag(archive["a"][index][wet][1:], -1) + np.diag(archive["c"][index][wet][:-1], 1)
    np.testing.assert_allclose(np.linalg.solve(matrix, rhs), raw, rtol=2e-13, atol=1e-15)
    damping = settings["dt_mom"] * settings["c_eps"] * archive["sqrttke"][index][wet] / archive["mwave"][index][wet]
    damping_change = -damping * raw
    diffusion_change = raw - matrix @ raw - damping_change
    np.testing.assert_allclose(np.dot(width, diffusion_change), 0, atol=1e-10)
    return sources, damping_change, diffusion_change, wet


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    run = load(spec["rollout"])
    run_spec = load(run["specification"])
    settings = load(run_spec["preparation"])["model_settings"]
    assert settings["enable_eke"] and not settings["enable_idemix"] and not settings["enable_store_cabbeling_heat"]
    assert run["status"] == "observed_euler_rollout_failure" and len(run["steps"]) == run["ordinary_steps"] == 2
    margin = run_spec["sign_margin_m2_s2"]
    observations, witnesses = [], []
    previous = None
    for step in run["steps"]:
        with np.load(checked(step["arrays"]), allow_pickle=False) as archive:
            wet = archive["water"]
            stock = archive["input_tke"]
            if previous is not None:
                np.testing.assert_array_equal(stock[wet], previous[wet])
            raw = archive["sol"]
            current = settings["dt_tracer"] * archive["tendency"]
            end = archive["final"]
            previous = end.copy()
            assert np.all(raw[wet] >= 0)
            np.testing.assert_allclose(end[wet], (raw + current)[wet], rtol=2e-13, atol=1e-15)
            old_plus_flux = stock + current
            negative = wet & (end < -margin)
            observations.append(
                dict(
                    step=step["step"],
                    old_plus_flux_minimum=float(old_plus_flux[wet].min()),
                    old_plus_flux_negative_levels=int(np.count_nonzero(wet & (old_plus_flux < -margin))),
                    actual_negative_levels=int(negative.sum()),
                )
            )
            for i, j, k in np.argwhere(negative):
                index = int(i), int(j), int(k)
                terms, damping, diffusion, column_wet = column_equation(archive, index[:2], settings)
                cell = np.flatnonzero(column_wet).tolist().index(k)
                witnesses.append(
                    dict(
                        step=step["step"],
                        owned_index=list(index),
                        incoming_m2_s2=float(stock[index]),
                        local_source_increments_m2_s2={key: float(v[cell]) for key, v in terms.items()},
                        implicit_diffusion_increment_m2_s2=float(diffusion[cell]),
                        implicit_damping_increment_m2_s2=float(damping[cell]),
                        solved_inventory_m2_s2=float(raw[index]),
                        old_state_transport_increment_m2_s2=float(current[index]),
                        old_stock_plus_transport_m2_s2=float(old_plus_flux[index]),
                        actual_final_m2_s2=float(end[index]),
                    )
                )
    assert witnesses and all(item["old_stock_plus_transport_m2_s2"] >= 0 for item in witnesses)
    report = dict(
        status="verified_split_tke_transport_failure",
        observations=observations,
        witnesses=witnesses,
        host_seconds=time.monotonic() - started,
        ordinary_steps=0,
        AD_calls=0,
        specification=specification,
        producer=ref(__file__),
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
