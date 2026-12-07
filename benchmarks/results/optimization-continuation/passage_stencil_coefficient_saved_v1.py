"""Find scalar stencil corrections consistent with saved passage transports."""

from pathlib import Path
import resource
import time

import numpy as np

from passage_stencil_holdout_saved_v1 import operator_history
from passage_transport_attribution_v1 import LD, ROOT, close, digest, load
from passage_transport_timing_saved_v1 import flux_history
from published_directional_ordinary_v1 import read, write


PREFIX = "passage-stencil-coefficient-saved-v1"


def measures(flux):
    gross = np.sum(abs(flux))
    signed = flux.sum(axis=-1)
    net = signed.sum()
    return np.array((gross + net, gross - net, gross - abs(signed).sum())) / 2


def merged(intervals):
    output = []
    for low, high in sorted(intervals):
        if output and low <= output[-1][1]:
            output[-1][1] = max(high, output[-1][1])
        else:
            output.append([low, high])
    return output


def intersect(a, b):
    return merged((max(al, bl), min(ah, bh)) for al, ah in a for bl, bh in b
                  if max(al, bl) <= min(ah, bh))


def allowed(flux, increment, target, tolerance):
    net_by_time = flux.sum(axis=-1)
    net = net_by_time.sum()
    absolute_net = abs(net_by_time).sum()
    assert abs(increment.sum(axis=-1)).max() < LD("1e-15")
    offsets = np.array((net, -net, -absolute_net))
    minimum = max(2 * (1 - tolerance) * target - offsets)
    maximum = min(2 * (1 + tolerance) * target - offsets)

    x, y = flux.ravel(), increment.ravel()
    initial = np.sum(abs(x))
    direction_norm = np.sum(abs(y))
    if direction_norm == 0:
        return [[LD(0), LD(np.inf)]] if minimum <= initial <= maximum else []
    # The reverse triangle inequality excludes coefficients beyond this limit.
    limit = (maximum + initial) / direction_norm
    sign_change = ((y > 0) & (x < 0)) | ((y < 0) & (x > 0))
    crossings = -x[sign_change] / y[sign_change]
    relevant = crossings < limit
    events, inverse = np.unique(crossings[relevant], return_inverse=True)
    jumps = np.zeros_like(events)
    np.add.at(jumps, inverse, 2 * abs(y[sign_change][relevant]))
    slope = np.sum(np.where(x == 0, abs(y), np.sign(x) * y))
    knots = np.r_[LD(0), events, limit]
    rates = slope + np.r_[LD(0), np.cumsum(jumps)]
    gross = initial + np.r_[LD(0), np.cumsum(rates * np.diff(knots))]
    delta = np.diff(gross)
    changing = delta != 0
    denominator = np.where(changing, delta, 1)
    lower = (minimum - gross[:-1]) / denominator
    upper = (maximum - gross[:-1]) / denominator
    low = np.maximum(0, np.where(changing, np.minimum(lower, upper), -np.inf))
    high = np.minimum(1, np.where(changing, np.maximum(lower, upper), np.inf))
    viable = (low <= high) & (changing | ((gross[:-1] >= minimum) & (gross[:-1] <= maximum)))
    width = np.diff(knots)[viable]
    return merged(zip(knots[:-1][viable] + width * low[viable], knots[:-1][viable] + width * high[viable], strict=True))


def main():
    began = time.monotonic()
    spec_name = f"{PREFIX}-specification.json"
    spec = read(spec_name)
    assert digest(Path(__file__)) == spec["producer_sha256"]
    holdout = load(spec["holdout"])
    holdout_spec = read("passage-stencil-holdout-saved-v1-specification.json", holdout["specification_sha256"])
    identity = load(holdout_spec["identity"])
    static = load(identity["static_order_evidence"])
    native = load(static["parent"])
    prior, report, coarse, fine = flux_history(holdout_spec)
    dt = LD(prior["dt_seconds"])
    start = int(holdout_spec["training_end_seconds"] / dt)
    block = prior["block_steps"]
    tolerance = LD(str(prior["comparison_fraction"]))
    fields, area5 = operator_history(native["runs"], static, identity, load(identity["decision_parent"]), dt)
    x = coarse[1:] + ((fine[1:].sum(axis=-1) - coarse[1:].sum(axis=-1))[:, None] * area5.ravel() / area5.sum())
    y = (-np.repeat(fields["coarse_velocity"], 2, axis=1) * area5 / LD(1e6)).reshape(x.shape)
    target = np.asarray(report["fine_transport_sv"], dtype=LD)
    coefficient = LD(str(holdout["coefficient"]))
    current = measures(x[-1:] + coefficient * y[-1:])
    close(abs(current / target[-1] - 1), holdout["outcomes"]["coarse_velocity"]["endpoint_relative_errors"])
    queries = {"endpoint": slice(-1, None),
               "hour_three": slice(start, start + block), "hour_four": slice(start + block, None)}
    ranges = {name: allowed(x[window], y[window], target[window].sum(axis=0), tolerance)
              for name, window in queries.items()}
    simultaneous = intersect(intersect(ranges["endpoint"], ranges["hour_three"]), ranges["hour_four"])
    terminal_stencil_misses = []
    earliest_common = [[LD(0), LD(np.inf)]]
    terminal_common = [[LD(0), LD(np.inf)]]
    valid_times = np.flatnonzero((target > 0).all(axis=1))
    for i in valid_times:
        bounds = allowed(x[i:i+1], y[i:i+1], target[i], tolerance)
        if i >= start:
            if not bounds:
                terminal_stencil_misses.append(int(i + 1))
            terminal_common = intersect(terminal_common, bounds)
        else:
            earliest_common = intersect(earliest_common, bounds)
    for name, window in queries.items():
        reference = target[window].sum(axis=0)
        for low, high in ranges[name]:
            for alpha in (low, (low + high) / 2, high):
                verified = measures(x[window] + alpha * y[window])
                assert abs(verified / reference - 1).max() <= tolerance + LD("1e-12")
    for low, high in simultaneous:
        alpha = (low + high) / 2
        for window in queries.values():
            assert abs(measures(x[window] + alpha * y[window]) / target[window].sum(axis=0) - 1).max() <= tolerance

    def floats(intervals):
        return [[float(low), float(high)] for low, high in intervals]

    output = ROOT / f"{PREFIX}-decision.json"
    assert not output.exists()
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    assert memory <= spec["memory_mib"]
    write(output, dict(
        status="verified_saved_passage_coefficient_feasibility", positive_scale_intervals={k: floats(v) for k, v in ranges.items()},
        endpoint_and_both_hours_common_intervals=floats(simultaneous),
        all_heldout_steps_common_intervals=floats(terminal_common),
        all_defined_training_steps_common_intervals=floats(earliest_common),
        heldout_steps_infeasible_at_any_scale=terminal_stencil_misses, fitted_coefficient=float(coefficient),
        original_coupled_gate_changed=False, new_ocean_steps=0, new_ocean_products=0,
        cpu_peak_rss_mib=memory, seconds=time.monotonic()-began, specification_sha256=digest(ROOT / spec_name),
        producer_sha256=digest(Path(__file__)),
    ))


if __name__ == "__main__":
    main()
