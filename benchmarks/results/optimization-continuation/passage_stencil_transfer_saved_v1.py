"""Test whether a coarse-stencil difference transfers to finer passage transport."""

from pathlib import Path
import time

import numpy as np

from passage_transport_attribution_v1 import LD, ROOT, arrays, close, digest, load
from passage_transport_history_v1 import section_series
from passage_transport_timing_saved_v1 import flux_history
from published_directional_ordinary_v1 import read, write


PREFIX = "passage-stencil-transfer-saved-v1"


def column_shear(velocity, area):
    weights = area.sum(axis=-1, keepdims=True)
    mean = np.sum(velocity * area, axis=-1, keepdims=True) / np.where(weights > 0, weights, 1)
    return (velocity - mean) * (area > 0)


def restrict(transports, area10):
    summed = transports.reshape((-1, 2, area10.shape[1])).sum(axis=1)
    return summed / np.where(area10 > 0, area10, 1)


def relative_norm(error, reference, area):
    return float(np.sqrt(np.sum(error**2 * area) / np.sum(reference**2 * area)))


def main():
    began = time.monotonic()
    spec_name = f"{PREFIX}-specification.json"
    spec = read(spec_name)
    assert digest(Path(__file__)) == spec["producer_sha256"]
    identity = load(spec["identity"])
    assert identity["status"] == "verified_flux_algebra_quadratic_forecast_rejected"
    stencil = load(identity["static_order_evidence"])
    assert stencil["status"] == "verified_static_order_diagnostic"
    assert stencil["parent"] == load(load(identity["decision_parent"])["full_window_budget"])["parent"]
    assert stencil["fields"] == identity["fields"][1]
    prior, report, coarse, fine = flux_history(spec)
    _, dt = prior["steps"], LD(prior["dt_seconds"])
    assert prior["comparison_fraction"] == spec["comparison_fraction"]
    final_step = stencil["samples"][-1]
    assert final_step["step"] == prior["steps"] and final_step["seconds"] == len(coarse[1:]) * dt
    assert spec["training_end_seconds"] < final_step["seconds"]

    earlier = [row["order"]["total"] for row in stencil["samples"] if row["seconds"] <= spec["training_end_seconds"]]
    slopes = np.array([row["cosine"] / row["norm_ratio"] for row in earlier if row["norm_ratio"] is not None], dtype=LD)
    coefficient = np.median(slopes)

    directions = ("zonal", "meridional", "vertical")
    with arrays(stencil["fields"]) as data:
        area10 = data["area"]
        fine_change, coarse_change = [
            column_shear(sum(data[f"{n}-{tag}"] for n in directions), area10)
            for tag in ("5km-minus-2p5km", "10km-minus-5km")
        ]
    norm_ratio = relative_norm(coarse_change, fine_change, area10)
    norm_product = np.sqrt(np.sum(coarse_change**2 * area10) * np.sum(fine_change**2 * area10))
    cosine = np.sum(coarse_change * fine_change * area10) / norm_product
    close([norm_ratio, cosine], [final_step["order"]["total"][key] for key in ("norm_ratio", "cosine")])
    assert np.isfinite(coefficient) and coefficient > 0

    budget = load(identity["decision_parent"])
    with arrays(budget["fields"][1]) as data:
        area5 = data["area"]
        full5 = column_shear(dt * data["AB-same-field-operator"].sum(axis=(0, 1)), area5)
    np.testing.assert_array_equal(area5.reshape(area10.shape[0], 2, area10.shape[1]).sum(1), area10)
    projection10 = restrict(full5 * area5, area10)
    close(projection10, -fine_change)

    def lift(field):
        return np.repeat(field, 2, axis=0) * (area5 > 0)

    projected = lift(projection10)
    remaining = full5 - projected
    np.testing.assert_allclose(np.sum(remaining * projected * area5), 0, rtol=0, atol=1e-8)
    np.testing.assert_allclose(restrict(remaining * area5, area10), 0, rtol=0, atol=1e-15)
    coarse_flux = coarse[-1].reshape(area5.shape)
    coarse_velocity = coarse_flux * LD(1e6) / np.where(area5 > 0, area5, 1)
    target = np.asarray(report["fine_transport_sv"][-1], dtype=LD)
    fine_net = fine[-1].sum()
    close(fine_net, target[0] - target[1])
    offset = (fine_net - coarse_flux.sum()) * LD(1e6) / area5.sum()
    wet = area5 > 0
    storage = load(spec["storage_verification"])
    assert storage["status"] == "independently_verified_storage_conditioned_transport"
    storage_name = "passage-transport-storage-v1-decision.json"
    benchmark = read(storage_name, storage["sources"][storage_name])["transport_sv"]
    close(section_series(coarse_velocity + offset * wet, area5), benchmark["storage_only"][-1])

    estimates = dict(
        saved_full_shear=full5,
        fine_shear_projected_to_10km=projected,
        fitted_10km_stencil=lift(-coefficient * coarse_change),
    )
    outcomes = {}
    for name, estimate in estimates.items():
        prediction = section_series(coarse_velocity + offset * wet + estimate, area5)
        close(prediction[0] - prediction[1], fine_net)
        errors = abs(prediction - target) / target
        outcomes[name] = dict(
            transport_sv=prediction.astype(float).tolist(), relative_error=errors.astype(float).tolist(),
            meets_scale=bool(max(errors) <= spec["comparison_fraction"]),
            relative_shear_error=relative_norm(estimate - full5, full5, area5),
        )
    close(outcomes["saved_full_shear"]["transport_sv"], benchmark["same_field_shear_and_storage"][-1])
    output = ROOT / f"{PREFIX}-decision.json"
    assert not output.exists()
    result = dict(
        status="verified_saved_passage_stencil_transfer", training_samples=len(slopes),
        training_coefficient=float(coefficient), per_time_training_coefficient_range=[float(slopes.min()), float(slopes.max())],
        exact_heldout_coefficient=float(cosine / norm_ratio), heldout_seconds=int(final_step["seconds"]),
        relative_L2_shear_lost_by_10km_aggregation=relative_norm(remaining, full5, area5),
        outcomes=outcomes, original_coupled_gate_changed=False, new_ocean_steps=0, new_ocean_products=0,
        seconds=time.monotonic()-began, specification_sha256=digest(ROOT / spec_name), producer_sha256=digest(Path(__file__)),
    )
    write(output, result)


if __name__ == "__main__":
    main()
