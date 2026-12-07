"""Reconstruct the observer weights without taking an ocean timestep."""

import hashlib
import json
from pathlib import Path
import platform
import sys
import time

from published_directional_ordinary_v1 import read, write
from published_directional_v1 import ROOT, TOPOLOGY, sha256
from published_inverse_ordinary_v1 import fixed_inputs


PREFIX = "published-inverse-weights-v1"


def main(output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from benchmarks.ad_demos.responses import Response
    from veros.core.special import tdma_

    started = time.monotonic()
    spec_name = f"{PREFIX}-specification.json"
    spec = read(spec_name)
    original = read(spec["ordinary_specification"], spec["ordinary_specification_sha256"])
    decision = read(spec["ordinary_decision"], spec["ordinary_decision_sha256"])
    layer = read(spec["historical_layer"], spec["historical_layer_sha256"])
    source, _, _ = fixed_inputs(original)
    runtime = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert runtime == source["runtime"]
    assert jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    raw_name = "published-inverse-ordinary-v1/result.json"
    raw = read(raw_name, decision["sources"][raw_name])
    assert decision["status"] == "two_radius_derivative_excluded" and layer["status"] == "verified_historical_layer_tangent"
    dtype = np.longdouble
    report = dict(status="running", input_maps=0, new_ocean_steps=0, new_ocean_products=0, paths={})
    write(output, report)
    ocean = ResearchOcean(dict(raw["config"], artifact_directory=str(output.parent)), CASES[original["case"]])
    assert ocean.prepared._template.settings.enable_neutral_nonstable_zero_slope
    response = Response(ocean, original["control_indices"], ocean.config)
    day, level = layer["day"], layer["level_bottom_up"]
    frame = layer["source_frame"]
    assert sha256(Path(frame["path"])) == frame["sha256"]
    with np.load(frame["path"], allow_pickle=False) as archive:
        initial = archive["value_temp"][2:-2, 2:-2, level, (1 + day) % 3].astype(dtype)
        longitude = (archive["value_xt"][2:-2] + 180) % 360 - 180
        latitude = archive["value_yt"][2:-2]
    north = ((longitude[:, None] > -80) & (longitude[:, None] < 20) &
             (latitude[None, :] > 15) & (latitude[None, :] < 65))
    np.testing.assert_array_equal(north, ocean.north)
    fields = (*TOPOLOGY, "area_t", "dzt", "zt", "hfacT")
    weights = {}
    labels = ["base", *(format(s * r, ".0e") for r in original["radii"] for s in (-1, 1))]
    assert len(labels) == spec["budget"]["input_maps"]
    for label in labels:
        row = raw["paths"][label]
        carry, _ = ocean.controls(response.full(jnp.asarray(row["controls"], dtype=jnp.float64)), phase_days=0)
        ocean.prepared.check_status(carry)
        report["input_maps"] += 1
        variables = carry.variables
        matches = {name: hashlib.sha256(np.ascontiguousarray(variables.get(name))).hexdigest() for name in fields}
        assert all(matches[name] == boundary["field_digests"][name] for boundary in row["boundaries"] for name in matches)
        area = np.asarray(variables.area_t[2:-2, 2:-2], dtype=dtype)
        fraction = np.asarray(variables.hfacT[2:-2, 2:-2, level], dtype=dtype)
        layer_area = area * fraction * north
        volume = layer_area * dtype(variables.dzt[level])
        assert np.min(volume) >= 0 and volume.sum() > 1
        weight = layer_area / layer_area.sum()
        np.testing.assert_allclose(weight, volume / volume.sum(), rtol=2e-18, atol=1e-23)
        weights[label] = weight
        report["paths"][label] = dict(controls=row["controls"], geometry_digests=matches,
                                      fixed_tracer_mean_k=float(np.sum(initial * weight)))
        write(output, report)
    support = weights["base"] > 0
    assert all(np.array_equal(w > 0, support) for w in weights.values())
    temp_range = np.ptp(initial[support])
    slopes = []
    for row in layer["comparison"]:
        r = row["radius"]
        plus, minus = (weights[format(s * r, ".0e")] for s in (1, -1))
        coefficient = (np.abs(plus - weights["base"]).sum() + np.abs(minus - weights["base"]).sum()) / (4 * dtype(r))
        frozen = np.sum((plus - minus) * initial) / (2 * dtype(r))
        slopes.append(dict(radius=r, tv_coefficient=float(coefficient), exact_fixed_tracer_slope_k=float(frozen),
                           live_slope_k=row["published_centered_k"]))
    observed = slopes[0]["live_slope_k"] - slopes[1]["live_slope_k"]
    frozen_gap = slopes[0]["exact_fixed_tracer_slope_k"] - slopes[1]["exact_fixed_tracer_slope_k"]
    bound_factor = sum(row["tv_coefficient"] for row in slopes)
    archive_path = output.with_name("weights.npz")
    with archive_path.open("xb") as stream:
        np.savez_compressed(stream, historical_temperature_k=initial, **weights)
    report.update(status="verified_weight_reconstruction", runtime=runtime, slopes=slopes,
                  observed_gap_k=observed, fixed_tracer_gap_k=frozen_gap, historical_temperature_range_k=float(temp_range),
                  conditional_live_weight_bound_k=float(temp_range * bound_factor),
                  range_needed_for_weights_to_explain_full_gap_k=abs(observed) / bound_factor,
                  array_archive=dict(path=str(archive_path.relative_to(ROOT)), sha256=sha256(archive_path)),
                  seconds=time.monotonic()-started, specification_sha256=sha256(ROOT / spec_name),
                  producer_sha256=sha256(Path(__file__)))
    write(output, report)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
