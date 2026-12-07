"""Close the saved east-entrance directional derivative discrepancy by layer."""

import json
from pathlib import Path
import time

import numpy as np

from passage_anisotropic_tangent_cpu_v1_verify import section_area
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent


def directional_residual(values, velocity):
    east = np.where(velocity > 0, values, 0).sum(axis=0)
    west = -np.where(velocity < 0, values, 0).sum(axis=0)
    return np.stack((east, west))


def main():
    began = time.monotonic()
    evidence_ref = ref(ROOT / "passage-anisotropic-tangent-195-cpu-v1-decision.json")
    evidence = json.loads(checked(evidence_ref).read_text())
    assert not evidence["local_tangent_passes"] and evidence["paired_selectors_unchanged"]
    report = json.loads(checked(evidence["report"]).read_text())
    with np.load(checked(report["tangent_endpoint"])) as tangent:
        u0 = tangent["velocity"].astype(np.longdouble)
        du = tangent["u_tangent"].astype(np.longdouble)
    area = section_area(195).astype(np.longdouble)
    area_derivative = section_area(196).astype(np.longdouble) - area
    base = u0 * area
    direction = du * area + u0 * area_derivative
    result = {}
    for trial in evidence["comparisons"]:
        radius = trial["radius_m"]
        one_sided = []
        for sign in (-1, 1):
            depth = 195 + sign * radius
            item = report["ordinary"][str(depth)]["endpoint"]
            with np.load(checked(item)) as snapshot:
                actual = snapshot["u"].astype(np.longdouble)
            residual = actual * section_area(depth) - base - sign * radius * direction
            one_sided.append(residual)
        centered = (one_sided[1] - one_sided[0]) / (2 * radius)
        by_cut = {}
        for j, cut in enumerate(evidence["sections_m"]):
            face = cut // 2500 - 1
            by_direction = directional_residual(centered[face], u0[face])
            by_side = [directional_residual(value[face], u0[face]).sum(axis=1) for value in one_sided]
            expected = (np.asarray(trial["independently_summed_FD_sv_per_m"])[j, :2] -
                np.asarray(evidence["tangent_sv_per_m"])[j, :2]) * 1e6
            np.testing.assert_allclose(by_direction.sum(axis=1), expected, atol=1e-7, rtol=0)
            by_cut[str(cut)] = dict(centered_error_by_layer_m3_per_s_per_m=by_direction[:, -8:].astype(float).tolist(),
                signed_centered_error_m3_per_s_per_m=float(by_direction[0].sum() - by_direction[1].sum()),
                directional_centered_errors_m3_per_s_per_m=by_direction.sum(axis=1).astype(float).tolist(),
                shallower_linear_remainder_m3_per_s=by_side[0].astype(float).tolist(),
                deeper_linear_remainder_m3_per_s=by_side[1].astype(float).tolist())
        result[str(radius)] = by_cut
    output = dict(status="verified_saved_endpoint_derivative_residual", tangent=evidence_ref, producer=ref(__file__),
        ordinary_steps=0, AD_calls=0, optimization_calls=0, cuts_by_radius=result, host_seconds=time.monotonic() - began)
    with (ROOT / "passage-195-endpoint-residual-v1-decision.json").open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
