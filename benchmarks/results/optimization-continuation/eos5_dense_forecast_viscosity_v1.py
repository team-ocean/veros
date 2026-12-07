"""Mechanical substep viscosities integrated along a retained event forecast."""
import mpmath as mp
import numpy as np

from eos5_column_reference_v2 import exact
from eos5_preceding_shear_reference_v2 import reference_mapping


def phase_means(host, out, trace, settings, splits):
    """Keep physical phase forcing fixed while integrating each smaller window."""
    duration = exact(host["dt_mom"]) / len(host["source_schedule"])
    ratio = exact(host["dt_tracer"]) / exact(host["dt_mom"])
    for phase, source in enumerate(host["source_schedule"]):
        prefix = f"phase{phase}_"
        n = int(trace[prefix + "segment_count"])
        dt = [exact(t) for t in trace[prefix + "segment_dt"][:n]]
        edge = [mp.mpf(0)]
        for t in dt:
            assert t > 0
            edge.append(edge[-1] + t)
        assert abs(edge[-1] - duration) <= mp.mpf("1e-13") * duration
        assert edge[-2] < duration
        edge[-1] = duration
        states = trace[prefix + "energy_path"][: n + 1]
        probes = (states[1:] + states[:-1]) / 2
        energy = [exact(y) for y in states[0]]
        integrated = []
        for part in range(splits):
            left, right = part * duration / splits, (part + 1) * duration / splits
            used = [
                (k, min(right, b) - max(left, a))
                for k, (a, b) in enumerate(zip(edge, edge[1:]))
                if max(left, a) < min(right, b)
            ]
            assert abs(sum(time for _, time in used) - (right - left)) <= mp.mpf("1e-70")
            fields = {key: out[key] for key in ("N", "M", "Q")}
            fields.update({key: trace[prefix + key] for key in ("end", "mean", "mean_mu", "mean_kh", "heat")})
            fields.update(
                fraction=out["phase_fractions"][phase],
                segment_dt=[time for _, time in used],
                segment_probe=np.stack([probes[k] for k, _ in used]),
                segment_event_threshold=np.zeros((len(used), len(energy))),
            )
            reference, _, _, _ = reference_mapping(
                fields,
                energy,
                dict(lagged_shear=host["preceding_shear"], eke_rate=source),
                dict(settings, dt_tracer=(right - left) * ratio),
                host["bg"],
                right - left,
            )
            energy = [mp.mpf(x) for x in reference["end"]]
            mean = [mp.mpf(x) for x in reference["mean_mu"]]
            assert min(mean) > 0
            integrated.append(mean)
            yield np.asarray(mean, dtype=float)
        for a, b in zip(energy, trace[prefix + "end"]):
            assert abs(a - exact(b)) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(a)
        for values, b in zip(zip(*integrated), trace[prefix + "mean_mu"]):
            a = sum(values) / splits
            assert abs(a - exact(b)) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(a)
