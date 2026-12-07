"""Reconstruct one-sided annual errors and endpoint activity without ocean calls."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular


ROOT = Path(__file__).resolve().parent


def reference(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    path = Path(item["path"])
    assert reference(path)["sha256"] == item["sha256"], path
    return path


def report(name):
    path = ROOT / name
    return json.loads(path.read_text()), reference(path)


def endpoint(item, label):
    with np.load(checked(item)) as arrays:
        wet = arrays["maskW"][2:-2, 2:-2, :-1].astype(bool)
        tau, previous = int(arrays["tau"]), int(arrays["taum1"])
        current_n2 = arrays["Nsqr"][2:-2, 2:-2, :-1, tau]
        previous_n2 = arrays["Nsqr"][2:-2, 2:-2, :-1, previous]
        current, old = (wet & (value < 0) for value in (current_n2, previous_n2))
        diffusivity = arrays["kappaH"][2:-2, 2:-2, :-1]
        used = wet & (diffusivity == 1.0)
        row = dict(
            label=label, source=item, shape=list(wet.shape), wet_internal_interfaces=int(wet.sum()),
            current_unstable_interfaces=int(current.sum()), previous_unstable_interfaces=int(old.sum()),
            stored_convective_diffusivity_interfaces=int(used.sum()),
            current_previous_activity_differences=int(np.count_nonzero(current != old)),
            stored_diffusivity_vs_previous_activity_differences=int(np.count_nonzero(used != old)),
            minimum_absolute_wet_Nsqr=float(np.min(np.abs(current_n2[wet]))),
            time_seconds=float(arrays["time"]), iteration=int(arrays["itt"]),
        )
    return row, current, used


def main():
    annual, annual_ref = report("noisy-annual-fixed-preflight-gpu/result.json")
    scales, scales_ref = report("noisy-annual-fixed-scale-probe-gpu/result.json")
    grid, grid_ref = report("fixed-grid-thirty-day-study-gpu/result.json")
    fine, fine_ref = report("fixed-grid-reference-thirty-day-gpu/result.json")
    verification, verification_ref = report("noisy-annual-scale-verification.json")
    assert annual["status"] == scales["status"] == grid["status"] == "failed"
    with np.load(checked(annual["linearization"])) as arrays:
        baseline, columns, cholesky = (arrays[key] for key in ("values", "columns", "cholesky"))

    def whiten(value):
        return solve_triangular(cholesky, value[:, :60].reshape(-1), lower=True)

    samples = []
    for source, rows in ((annual_ref, annual["derivative_samples"]), (scales_ref, scales["derivative_samples"])):
        for original in rows:
            control, epsilon = original["control"], original["epsilon"]
            with np.load(checked(original["arrays"])) as arrays:
                plus, minus = arrays["plus"], arrays["minus"]
            target = whiten(columns[control])
            positive = whiten(plus - baseline) - epsilon * target
            negative = whiten(minus - baseline) + epsilon * target
            even, odd = (positive + negative) / 2, (positive - negative) / 2
            maximum = float(max(np.linalg.norm(positive), np.linalg.norm(negative)))
            if "remainder_norm" in original:
                assert np.isclose(maximum, original["remainder_norm"], rtol=1e-10, atol=1e-18)
            samples.append(dict(
                parent=source, arrays=original["arrays"], control=control, epsilon=epsilon,
                positive_remainder_norm=float(np.linalg.norm(positive)),
                negative_remainder_norm=float(np.linalg.norm(negative)),
                even_remainder_norm=float(np.linalg.norm(even)), odd_remainder_norm=float(np.linalg.norm(odd)),
                positive_remainder_by_observation_time=np.linalg.norm(positive.reshape(3, 60), axis=1).tolist(),
                negative_remainder_by_observation_time=np.linalg.norm(negative.reshape(3, 60), axis=1).tolist(),
                even_remainder_by_observation_time=np.linalg.norm(even.reshape(3, 60), axis=1).tolist(),
                odd_remainder_by_observation_time=np.linalg.norm(odd.reshape(3, 60), axis=1).tolist(),
                central_derivative_error_norm=float(np.linalg.norm(odd) / epsilon),
                original_groups_passed=original["groups_passed"],
            ))

    endpoints = []
    masks = []
    for label, item in (
        ("annual frozen preparation, day 360", annual["prepared_state"]),
        ("grid coordinate 0 endpoint, day 30", grid["evaluations"][0]["state"]),
        ("grid coordinate 0.05 endpoint, day 30", grid["evaluations"][1]["state"]),
        ("independent refined reference endpoint, day 30", fine["samples"][-1]["state"]),
    ):
        row, current, used = endpoint(item, label)
        endpoints.append(row)
        masks.append((current, used))
    coarse_differences = dict(
        coordinates=[0, 0.05], same_index_current_activity_differences=int(np.count_nonzero(masks[1][0] != masks[2][0])),
        same_index_stored_diffusivity_activity_differences=int(np.count_nonzero(masks[1][1] != masks[2][1])),
        scope="Same native topology at different vertical coordinates. These are not the failed +/-0.001 endpoints. No causal inference follows.",
    )
    sources = []
    for path in (
        "veros/core/tke.py", "veros/core/isoneutral/isoneutral.py", "veros/core/advection.py",
        "veros/core/external/solvers/scipy_jax.py", "veros/remapping.py", "benchmarks/ad_demos/research_ocean.py",
    ):
        item = reference(path)
        item["matches_annual_source"] = item["sha256"] == annual["provenance"]["source_sha256"][path]
        item["matches_grid_source"] = item["sha256"] == grid["provenance"]["source_sha256"][path]
        assert item["matches_annual_source"] and item["matches_grid_source"], path
        sources.append(item)
    result = dict(
        status="passed", producer=reference(__file__), parents=[annual_ref, scales_ref, grid_ref, fine_ref, verification_ref],
        linearization=annual["linearization"], sources=sources, annual_samples=samples,
        endpoint_activity=endpoints, coarse_activity_comparison=coarse_differences,
        failed_FD_endpoint_activity_available=False,
        missing_data="Annual perturbation files contain observations only. Grid FD files contain profiles only; the ice probe contains surface forcing samples, not 3-D endpoint Nsqr. No complete per-step convective masks are saved.",
        source_hypotheses=[
            "With prognostic TKE disabled, set_tke_diffusivities still switches kappaH from 1e-5 to 1 m2/s at Nsqr<0. Density compensation can leave finite T/S gradients near that boundary. Per-step activity and coefficient differences must be measured before attribution.",
            "Nonstable neutral quadrature, Superbee branches and pressure-solver rounding remain alternatives. At zero control K_iso_steep equals K_iso_0, suppressing a simple K11/K22 floor-to-taper jump; neutral mask differences alone do not demonstrate a discontinuity.",
        ],
        proposed_next_test="Replay the already tested thirty-day grid coordinates 0.05 and +/-0.001, preserving sources, settings and ordinary endpoint profiles. Record input-slot Nsqr<0 and actual kappaH at every step. Save first changed-interface inputs and independently reconstruct the original vertical T/S mixing solve and its flux. Only if a coefficient jump is observed consider a separately specified frozen-activity diagnostic; do not adopt it as physics or relax a failed gate.",
        mechanism_identified=False, original_numerical_admission_passes=False, acceptance_criteria_changed=False,
        new_ocean_steps=0, new_AD_calls=0, noisy_fit_performed=False, grid_fit_performed=False,
        scope="Saved-array arithmetic and source-compatible hypothesis ranking. Positive/negative asymmetry does not identify a branch, compiler transformation or inaccurate derivative. Endpoint activity counts do not establish trajectory mask switching, and refined-grid counts are not compared indexwise. All original scientific and derivative failures remain failed.",
    )
    destination = ROOT / "response_floor_saved_diagnosis.json"
    assert not destination.exists(), destination
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status=result["status"], samples=len(samples), endpoints=len(endpoints), new_ocean_steps=0)))


if __name__ == "__main__":
    main()
