"""Verify the bounded recipient switch on the captured global state."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np

from published_directional_ordinary_v1 import read
from published_directional_v1 import ROOT, sha256
from published_inverse_bounded_allocation_saved_v1 import LD, oracle


PREFIX = "published-inverse-allocation-zero-v1"


def main(output):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    from benchmarks.ad_demos.baseline import configure

    configure("cpu")
    import jax
    import jax.numpy as jnp
    from veros.core import tke_energy

    spec_name = f"{PREFIX}-specification.json"
    spec = read(spec_name)
    parent = read(spec["parent"], spec["parent_sha256"])
    assert parent["status"] == "verified_domain_bounded_allocation"
    assert sha256(Path(tke_energy.__file__)) == parent["allocation_source_sha256"]
    raw_name = "published-inverse-bounded-allocation-v1/result.json"
    guard_name = "published-inverse-bounded-allocation-v1-guard.json"
    report, guard = [read(name, parent["sources"][name]) for name in (raw_name, guard_name)]
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == guard["public_head"]
    assert not subprocess.check_output(["git", "status", "--porcelain"], text=True)
    target = report["target"]
    focal = (target["owned_x"], target["owned_y"], report["level"])
    dt = LD(report["dt"])
    trace = report["paths"][spec["path"]]
    archive_path = ROOT / trace["array"]["path"]
    assert sha256(archive_path) == trace["array"]["sha256"]
    with np.load(archive_path, allow_pickle=False) as archive:
        old, area, nominal, zt, depth, wet = [archive[name] for name in ("prior", "area", "dzw", "zt", "depth", "mask_w")]
    nominal[-1] *= 0.5
    weights = np.maximum(0, 1 - np.maximum(0, (-depth[..., None] - zt) / nominal)) * wet
    volume = area[..., None] * nominal * wet
    available = old * weights
    power = LD(trace["power"])
    assert power < 0 and old[focal] > 0 and volume[focal] > 0
    volume_jax, available_jax = jnp.asarray(volume), jnp.asarray(available)

    @jax.jit
    def native(energy):
        edited = available_jax.at[focal].set(energy * weights[focal])
        return tke_energy.redistribute(float(power), edited, volume_jax, float(dt))

    volume = volume.astype(LD)

    def independent(energy, *, active_at_zero=False):
        edited = available.astype(LD)
        edited[focal] = energy * weights[focal]
        result = oracle(edited, volume, power, dt)
        r = abs(result[0, 0, -1])
        positive = np.maximum(0, edited[..., :-1])
        ratio = positive / (positive + dt * r)
        slope = (volume[..., :-1] * ratio**2).sum() + volume[..., -1].sum()
        tangent = np.zeros_like(edited)
        if energy > 0 or active_at_zero:
            explicit = dt * r**2 * LD(weights[focal]) / (edited[focal] + dt * r)**2
            rate_product = -volume[focal] * explicit / slope
            tangent[..., :-1] = ratio**2 * rate_product
            tangent[..., -1] = rate_product
            tangent[focal] += explicit
        return result, tangent * np.sign(power)

    branches = {}
    for label, point in (("positive", float(old[focal])), ("zero", 0.0), ("negative", -float(old[focal]))):
        native_value, native_product = map(np.asarray, jax.jvp(native, (point,), (1.0,)))
        reference_value, reference_product = independent(LD(point))
        np.testing.assert_allclose(native_value, reference_value, rtol=1e-12, atol=1e-22)
        np.testing.assert_allclose(native_product, reference_product, rtol=spec["jvp_rtol"], atol=spec["jvp_atol"])
        conservation = (volume * native_product).sum()
        scale = (volume * abs(native_product)).sum()
        assert abs(conservation) <= LD("1e-12") * scale
        branches[label] = dict(tke_j_per_kg=point, native_focal_rate_product=float(native_product[focal]),
                               conservation_defect=float(conservation),
                               max_product_error=float(np.max(abs(native_product-reference_product))))
    base, right = independent(LD(0), active_at_zero=True)
    left = independent(LD(0))[1]
    assert left[focal] == 0 and right[focal] < 0
    native_zero = np.asarray(native(0.0))
    samples = []
    for radius in spec["diagnostic_tke_offsets_j_per_kg"]:
        actual_left = (native_zero - np.asarray(native(-radius))) / radius
        right_output = np.asarray(native(radius))
        actual_right = (right_output - native_zero) / radius
        assert not actual_left.any()
        assert abs((volume * right_output).sum() - power) <= LD("3e-14") * abs(power)
        independent_right = (independent(LD(radius))[0][focal] - base[focal]) / LD(radius)
        np.testing.assert_allclose(actual_right[focal], independent_right, rtol=1e-10, atol=1e-15)
        samples.append(dict(offset=radius, native_left_focal=float(actual_left[focal]), native_right_focal=float(actual_right[focal])))
    np.testing.assert_allclose(samples[-1]["native_right_focal"], right[focal], rtol=spec["one_sided_rtol_at_smallest_offset"])
    result = dict(status="verified_continuous_bounded_recipient_kink", branches=branches,
                  independent_left_focal=float(left[focal]), independent_right_focal=float(right[focal]),
                  samples=samples, new_ocean_steps=0, new_ocean_products=0, isolated_jvp_calls=len(branches),
                  sources={name: sha256(ROOT / name) for name in (spec_name, spec["parent"], raw_name, guard_name)},
                  verifier_sha256=sha256(Path(__file__)))
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["status"], result["independent_left_focal"], result["independent_right_focal"])


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
