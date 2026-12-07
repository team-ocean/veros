"""Independently verify and attribute the first seasonal EKE deficit."""

import json
import time
from pathlib import Path

import numpy as np
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-seasonal-eke-balance-v2"


def load(item):
    return json.loads(checked(item).read_text())


def balance(arrays, seasonal_step, settings, margin):
    wet = arrays["water"]
    np.testing.assert_array_equal(wet, seasonal_step["water"])
    width = arrays["width"]
    dt = settings["dt_tracer"]
    scale = dt * arrays["nominal_width"] / width
    source_terms = {
        f"{name}_m2_s2": sign * arrays[name] * scale
        for name, sign in (
            ("K_diss_gm", 1),
            ("K_diss_h", 1),
            ("P_diss_skew", -1),
            ("P_diss_hmix", -1),
            ("P_diss_iso", -1),
        )
    }
    rhs = arrays["incoming"] + sum(source_terms.values())
    np.testing.assert_allclose(rhs[wet], arrays["rhs"][wet], rtol=2e-13, atol=1e-15)
    raw = arrays["raw"]
    left = np.where(arrays["edge"], arrays["b_edge"], arrays["b"]) * raw
    shared = wet[..., 1:] & wet[..., :-1]
    left[..., 1:] += np.where(shared, arrays["a"][..., 1:] * raw[..., :-1], 0)
    left[..., :-1] += np.where(shared, arrays["c"][..., :-1] * raw[..., 1:], 0)
    np.testing.assert_allclose(left[wet], rhs[wet], rtol=2e-13, atol=1e-15)
    damping = dt * arrays["c_int"] * raw
    column_residual = np.sum(np.where(wet, width * (raw + damping - rhs), 0), axis=-1)
    assert np.max(np.abs(column_residual)) < 1e-10
    dissipation = arrays["c_int"] * raw * width / arrays["nominal_width"]
    np.testing.assert_allclose(dissipation[wet], seasonal_step["eke_diss_iw"][wet], rtol=2e-13, atol=1e-15)
    eps = settings["AB_eps"]
    advection = dt * ((1.5 + eps) * arrays["current_adv"] - (0.5 + eps) * arrays["prior_adv"])
    final = arrays["horizontal"] + advection
    np.testing.assert_allclose(final[wet], arrays["final"][wet], rtol=2e-13, atol=1e-15)
    np.testing.assert_allclose(final[wet], seasonal_step["eke"][wet], rtol=2e-13, atol=1e-15)
    rhs_integral = np.sum(np.where(wet, width * rhs, 0), axis=-1)
    failed = wet & ((raw < -margin) | (final < -margin))
    witness = []
    for i, j, k in np.argwhere(failed):
        p = int(i), int(j), int(k)
        witness.append(
            dict(
                owned_index=list(p),
                incoming_m2_s2=float(arrays["incoming"][p]),
                signed_local_source_increments={key: float(value[p]) for key, value in source_terms.items()},
                rhs_m2_s2=float(rhs[p]),
                rhs_column_integral_m3_s2=float(rhs_integral[p[:2]]),
                raw_m2_s2=float(raw[p]),
                horizontal_diffusion_increment_m2_s2=float(arrays["horizontal"][p] - raw[p]),
                advection_increment_m2_s2=float(advection[p]),
                final_m2_s2=float(final[p]),
            )
        )
    return dict(
        stage_negative_levels={
            key: int(np.count_nonzero(wet & (value < -margin)))
            for key, value in (
                ("incoming", arrays["incoming"]),
                ("rhs", rhs),
                ("implicit", raw),
                ("after_horizontal", arrays["horizontal"]),
                ("final", final),
            )
        },
        maximum_implicit_column_defect_m3_s2=float(np.max(np.abs(column_residual))),
        minimum_wet_rhs_column_integral_m3_s2=float(rhs_integral[wet[..., -1]].min()),
        wet_negative_rhs_integral_columns=int(np.count_nonzero(wet[..., -1] & (rhs_integral < -1e-10))),
        witnesses=witness,
    )


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    checked(spec["first_comparison_log"])
    observer = load(spec["observed"])
    baseline = load(spec["baseline"])
    options = load(observer["specification"])
    assert options["seasonal_failure"] == spec["baseline"]
    assert observer["status"] == baseline["status"] == "observed_seasonal_transfer_failure"
    assert observer["ordinary_steps"] == baseline["ordinary_steps"] == options["observed_step"]
    settings = load(options["preparation"])["model_settings"]
    assert settings["enable_eke"] and not settings["enable_idemix"] and not settings["enable_store_cabbeling_heat"]
    end = observer["steps"][-1]
    exact_prefix = 0
    for old, new in zip(baseline["steps"], observer["steps"], strict=True):
        assert old["step"] == new["step"] and old.get("failure_gate") == new.get("failure_gate")
        old_minima = [old[key] for key in ("raw_minimum_m2_s2", "final_minimum_m2_s2", "eke_minimum_m2_s2")]
        new_minima = [new[key] for key in ("raw_minimum_m2_s2", "final_minimum_m2_s2", "eke_minimum_m2_s2")]
        np.testing.assert_allclose(new_minima, old_minima, rtol=2e-13, atol=1e-15)
        exact_prefix += old_minima == new_minima
    with (
        np.load(checked(observer["eke_source_stages"]), allow_pickle=False) as stages,
        np.load(checked(baseline["steps"][-1]["arrays"]), allow_pickle=False) as seasonal,
        np.load(checked(end["arrays"]), allow_pickle=False) as replay,
    ):
        margin = options["sign_margin_m2_s2"]
        wet = replay["water"]
        np.testing.assert_array_equal(wet, seasonal["water"])
        np.testing.assert_array_equal(wet & (replay["eke"] < -margin), wet & (seasonal["eke"] < -margin))
        replay_defect = float(np.max(np.abs(replay["eke"][wet] - seasonal["eke"][wet])))
        assert replay_defect < spec["cross_program_absolute_tolerance_m2_s2"]
        ledger = balance(stages, replay, settings, margin)
    assert ledger["stage_negative_levels"]["final"] == end["eke_negative_levels"]
    report = dict(
        status="verified_seasonal_eke_failure",
        cross_program_maximum_eke_difference_m2_s2=replay_defect,
        observed_step=options["observed_step"],
        exact_minima_steps=exact_prefix,
        **ledger,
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
