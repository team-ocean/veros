"""Bound the role of timing in the saved fixed-density transport discrepancy."""

from itertools import combinations
from pathlib import Path
import time

import numpy as np

from passage_transport_attribution_v1 import LD, ROOT, arrays, digest, load
from published_directional_ordinary_v1 import read, write


PREFIX = "passage-transport-timing-saved-v1"


def resultants(flux):
    east = np.maximum(flux, 0).sum(axis=-1)
    west = np.maximum(-flux, 0).sum(axis=-1)
    return np.stack((east, west, np.minimum(east, west)), axis=-1)


def flux_history(spec):
    verified = load(spec["history_verification"])
    assert verified["status"] == "independently_verified_passage_transport_history"
    names = verified["sources"]
    prior_spec_name = "passage-transport-history-v1-specification.json"
    old = read(prior_spec_name, names[prior_spec_name])
    endpoint = load(old["endpoint"])
    earlier = read("passage-transport-attribution-v1-specification.json", endpoint["specification_sha256"])
    decision = load(earlier["momentum_decision"])
    native = load(load(decision["full_window_budget"])["parent"])
    assert not native["original_coupled_transport_gate_passes"]
    assert [row["horizontal_refinement"] for row in native["runs"]] == [2, 4]
    histories = []
    for row in native["runs"]:
        face = 6 * row["horizontal_refinement"] + 1
        with arrays(row["endpoint"]) as saved:
            area = saved["dyt"][2:-2, None].astype(LD) * saved["dzt"].astype(LD) * saved["hfacU"][face, 2:-2]
        with arrays(row["initial"]) as initial, arrays(row["work_velocity_archive"]) as archive:
            snapshots = [initial["u"][face, 2:-2, :, int(initial["tau"])]]
            snapshots.extend(archive[f"u-{index:03d}"][face, 2:-2] for index in range(old["steps"]))
        histories.append(np.stack(snapshots).astype(LD).reshape(len(snapshots), -1) * area.ravel() / LD(1e6))
    report_name = "passage-transport-history-v1-decision.json"
    report = read(report_name, names[report_name])
    coarse, fine = histories
    np.testing.assert_allclose(resultants(coarse[1:]), report["transport_sv"]["coarse"], rtol=2e-10, atol=2e-12)
    np.testing.assert_allclose(resultants(fine[1:]), report["fine_transport_sv"], rtol=2e-10, atol=2e-12)
    return old, report, coarse, fine


def piecewise_trajectory(coarse):
    """Split interpolated cell fluxes at zero crossings and paired-flux switches."""
    times = [LD(0)]
    fluxes = [coarse[0]]
    for i, (start, end) in enumerate(zip(coarse[:-1], coarse[1:], strict=True)):
        start_net, end_net = start.sum(), end.sum()
        start_all, end_all = np.r_[start, start_net], np.r_[end, end_net]
        changes_sign = ((start_all < 0) & (end_all > 0)) | ((start_all > 0) & (end_all < 0))
        crossing = start_all[changes_sign] / (start_all[changes_sign] - end_all[changes_sign])
        for frac in np.unique(np.r_[crossing, LD(1)]):
            times.append(LD(i) + frac)
            fluxes.append(end if frac == 1 else start + frac * (end - start))
    times = np.asarray(times)
    assert np.all(np.diff(times) > 0)
    return times, resultants(np.asarray(fluxes))


def meeting_intervals(times, model, target, tolerance):
    relative = (model - target) / target
    start, delta = relative[:-1], np.diff(relative, axis=0)
    changing = delta != 0
    denominator = np.where(changing, delta, 1)
    lower = (-tolerance - start) / denominator
    upper = (tolerance - start) / denominator
    low = np.maximum(0, np.where(changing, np.minimum(lower, upper), -np.inf).max(axis=1))
    high = np.minimum(1, np.where(changing, np.maximum(lower, upper), np.inf).min(axis=1))
    matches = (low <= high) & np.all(changing | (abs(start) <= tolerance), axis=1)
    return np.column_stack((times[:-1] + np.diff(times) * low, times[:-1] + np.diff(times) * high))[matches]


def minimax_endpoint(times, model, target):
    relative = (model - target) / target
    signed = np.column_stack((relative, -relative))
    start, delta = signed[:-1], np.diff(signed, axis=0)
    positions = [np.zeros(len(start), dtype=LD), np.ones(len(start), dtype=LD)]
    for i, j in combinations(range(signed.shape[1]), 2):
        denominator = delta[:, i] - delta[:, j]
        root = np.divide(start[:, j] - start[:, i], denominator, out=np.zeros_like(denominator), where=denominator != 0)
        positions.append(np.clip(root, 0, 1))
    fractions = np.asarray(positions)
    envelope = (start + fractions[..., None] * delta).max(axis=-1)
    k, segment = np.unravel_index(envelope.argmin(), envelope.shape)
    fraction = fractions[k, segment]
    return (envelope[k, segment], times[segment] + fraction * (times[segment + 1] - times[segment]))


def main():
    began = time.monotonic()
    spec_name = f"{PREFIX}-specification.json"
    spec = read(spec_name)
    assert digest(Path(__file__)) == spec["producer_sha256"]
    prior, report, coarse, fine = flux_history(spec)
    bound = LD(str(prior["comparison_fraction"]))
    assert float(bound) == spec["comparison_fraction"]
    times, model = piecewise_trajectory(coarse)
    targets = resultants(fine[1:])
    possible, impossible, blocked = [], [], []
    earliest = LD(0)
    for step, target in enumerate(targets, start=1):
        if not (target > 0).all():
            continue
        choices = meeting_intervals(times, model, target, bound)
        if not len(choices):
            impossible.append(step)
            continue
        possible.append(step)
        forward = choices[choices[:, 1] >= earliest]
        if len(forward):
            earliest = max(earliest, forward[0, 0])
        else:
            blocked.append(step)

    assert len(possible) + len(impossible) == sum((targets > 0).all(axis=1))
    target = targets[-1]
    error, best_time = minimax_endpoint(times, model, target)
    eps = LD("1e-12")
    assert len(meeting_intervals(times, model, target, error + eps))
    assert not len(meeting_intervals(times, model, target, error - eps))
    index = min(int(best_time), len(coarse) - 2)
    fraction = best_time - index
    actual = resultants(coarse[index] * (1 - fraction) + coarse[index + 1] * fraction)
    np.testing.assert_allclose(abs(actual / target - 1).max(), error, rtol=2e-12, atol=1e-14)
    dt = prior["dt_seconds"]
    assert report["times_seconds"] == list(range(dt, dt * len(fine), dt))
    output = ROOT / f"{PREFIX}-decision.json"
    assert not output.exists()
    write(output, dict(
        status="verified_saved_passage_timing_bound", comparison_fraction=float(bound),
        interval_knots=len(times), defined_fine_steps=len(possible) + len(impossible),
        independently_phase_matchable_steps=len(possible), impossible_even_with_arbitrary_coarse_time=impossible,
        additional_open_steps_blocked_in_ordered_matching_of_feasible_subset=blocked,
        endpoint=dict(
            ordinary_error=float(abs(model[-1] / target - 1).max()),
            smallest_possible_error=float(error), coarse_time_seconds=float(best_time * dt),
            fine_sv=target.astype(float).tolist(), matched_coarse_sv=actual.astype(float).tolist(),
            meets_scale_at_some_saved_time=bool(error <= bound),
        ),
        original_coupled_spatial_gate_changed=False, new_ocean_steps=0, new_ocean_products=0,
        seconds=time.monotonic()-began, specification_sha256=digest(ROOT / spec_name), producer_sha256=digest(Path(__file__)),
    ))


if __name__ == "__main__":
    main()
