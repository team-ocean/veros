"""Separate discarded fine velocity structure from the coarse trajectory error."""

import json
from pathlib import Path
import time

import numpy as np

from passage_coarse_prolongation_v1 import DIRECTIONS, GEOMETRY, native_functions, refine_geometry, save, split_faces
from passage_transport_attribution_v1 import LD, ROOT, arrays, digest, load


PREFIX = "passage-coarse-lift-attribution-v1"


def restrict(fine_velocity, fine_fraction, coarse_fraction):
    shape = coarse_fraction[1:-2, 2:-2].shape
    result = np.zeros_like(coarse_fraction, dtype=LD)
    pairs = (fine_velocity * fine_fraction)[1:-1:2, 2:-2].reshape(shape[0], shape[1], 2, shape[2])
    volume = coarse_fraction[1:-2, 2:-2]
    result[1:-2, 2:-2] = pairs.mean(axis=2) / np.where(volume > 0, volume, 1)
    assert not np.any(result[coarse_fraction == 0])
    return result


def main():
    started = time.monotonic()
    spec_path = ROOT / f"{PREFIX}-specification.json"
    spec = json.loads(spec_path.read_text())
    assert digest(Path(__file__)) == spec["producer_sha256"]
    first = load(spec["predictor_decision"])
    assert first["status"] == "scored_coarse_only_predictor" and not first["predicted_transport_summary"]["endpoint_and_all_hours_pass"]
    old_spec = load(dict(path="passage-coarse-prolongation-v1-specification.json", sha256=first["specification_sha256"]))
    native, decision = (load(old_spec[name]) for name in ("native_case", "archive_decision"))
    predictor = dict(path="passage-coarse-prolongation-v1/prediction.npz", sha256=first["predictor_sha256"])
    with arrays(predictor) as archive:
        coarse_estimate = archive["same_field"]
        area = archive["area"]
    directional, reconstruct_w, _ = native_functions(old_spec["operator_source"])
    coarse, fine = native["runs"]
    with arrays(coarse["initial"]) as data:
        cg = {name: data[name] for name in GEOMETRY}
    fg = refine_geometry(cg)
    with arrays(fine["initial"]) as data:
        u, v = (data[name][..., int(data["tau"])].astype(LD) for name in ("u", "v"))
        for name in GEOMETRY:
            np.testing.assert_array_equal(fg[name], data[name])
    cface, fface = 6 * coarse["horizontal_refinement"] + 1, 6 * fine["horizontal_refinement"] + 1
    weights = (fg["dyt"][2:-2, None] * fg["dzt"] * fg["hfacU"][fface, 2:-2]).reshape(area.shape[0], 2, area.shape[1])
    nz_area = np.where(area > 0, area, 1)
    np.testing.assert_array_equal(weights.sum(axis=1), area)

    def stage(u_f, v_f):
        d = directional(fg, u_f, v_f, reconstruct_w(fg, u_f, v_f), fface)
        matrix = np.stack([d[name] for name in DIRECTIONS]).reshape((3,) + weights.shape)
        return (matrix * weights).sum(axis=2) / nz_area

    def remap(u_f, v_f):
        cu = restrict(u_f, fg["hfacU"], cg["hfacU"])
        cv = restrict(v_f.swapaxes(0, 1), fg["hfacV"].swapaxes(0, 1), cg["hfacV"].swapaxes(0, 1)).swapaxes(0, 1)
        return cu, cv

    count, dt = old_spec["steps"], LD(old_spec["dt_seconds"])
    labels = ("lifted", "fine", "mirrored", "quadratic_mode")
    stages = {name: [] for name in labels}
    maximum_hidden_face_residual, maximum_quadratic_residual = 0.0, 0.0
    with arrays(fine["work_velocity_archive"]) as archive:
        for step in range(count):
            cu, cv = remap(u, v)
            lu = split_faces(cg["hfacU"], fg["hfacU"], cu)
            lv = split_faces(cg["hfacV"].swapaxes(0, 1), fg["hfacV"].swapaxes(0, 1), cv.swapaxes(0, 1)).swapaxes(0, 1)
            mu, mv = 2 * lu - u, 2 * lv - v
            for got, expected in zip(remap(mu, mv) + remap(lu, lv), (cu, cv, cu, cv), strict=True):
                np.testing.assert_allclose(got, expected, rtol=2e-10, atol=2e-15)
                maximum_hidden_face_residual = max(maximum_hidden_face_residual, float(np.max(abs(got - expected))))
            parent = directional(cg, cu, cv, reconstruct_w(cg, cu, cv), cface)
            parent = np.stack([parent[name] for name in DIRECTIONS])
            lift = stage(lu, lv) - parent
            actual = stage(u, v) - parent
            mirror = stage(mu, mv) - parent
            mode = stage(u - lu, v - lv)
            quadratic_error = (actual + mirror) / 2 - lift - mode
            np.testing.assert_allclose(quadratic_error, 0, rtol=0, atol=2e-23)
            maximum_quadratic_residual = max(maximum_quadratic_residual, float(np.max(abs(quadratic_error))))
            for name, result in zip(labels, (lift, actual, mirror, mode), strict=True):
                stages[name].append(result)
            if step + 1 < count:
                u, v = (archive[f"{name}-{step:03d}"].astype(LD) for name in ("u", "v"))
    ab = LD(str(fine["settings"]["AB_eps"]))
    corrected = {name: (LD("1.5") + ab) * np.asarray(values) - (LD("0.5") + ab) * np.concatenate(
        (np.zeros_like(values[0][None]), values[:-1])) for name, values in stages.items()}
    with arrays(decision["fields"][1]) as archive:
        np.testing.assert_allclose(corrected["fine"], archive["AB-same-field-operator"], atol=2e-24, rtol=2e-10)
    total_area = area.sum(axis=-1, keepdims=True)

    def cumulative(accel):
        velocity = np.cumsum(dt * accel.sum(axis=1), axis=0)
        mean = (velocity * area).sum(axis=-1, keepdims=True) / np.where(total_area > 0, total_area, 1)
        return (velocity - mean) * (area > 0)

    histories = {name: cumulative(value) for name, value in corrected.items()}
    histories["coarse_prediction"] = cumulative(coarse_estimate)
    fine_shear, lifted, mirror = (histories[name] for name in ("fine", "lifted", "mirrored"))
    unresolved = fine_shear - lifted
    odd = (fine_shear - mirror) / 2
    np.testing.assert_allclose(unresolved, odd + histories["quadratic_mode"], atol=2e-13, rtol=2e-10)
    prediction_error = fine_shear - histories["coarse_prediction"]
    coarse_state = lifted - histories["coarse_prediction"]

    def measure(which):
        truth, error, hidden = fine_shear[which], prediction_error[which], unresolved[which]
        angular = np.sum(hidden * error * area) / np.sum(error**2 * area)
        norm_truth = np.sqrt(np.sum(truth**2 * area))
        norm = lambda value: np.sqrt(np.sum(value[which]**2 * area)) / norm_truth
        return dict(unresolved_error_projection=float(angular), coarse_state_error_projection=float(np.sum(coarse_state[which] * error * area) / np.sum(error**2 * area)),
                    unresolved_relative_to_fine=float(norm(unresolved)), coarse_state_relative_to_fine=float(norm(coarse_state)),
                    quadratic_mode_relative_to_fine=float(norm(histories["quadratic_mode"])),
                    same_coarse_state_worst_case_lower_bound_relative_to_fine=float(norm(odd)))

    path = ROOT / f"{PREFIX}-fields.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, **histories, area=area)
    result = dict(status="verified_coarse_lift_error_partition", coarse_steps=count, maximum_equal_face_residual_m_per_s=maximum_hidden_face_residual,
                  maximum_quadratic_acceleration_residual_m_per_s2=maximum_quadratic_residual,
                  full_history=measure(slice(None)), endpoint=measure(-1), payload_sha256=digest(path),
                  new_ocean_steps=0, new_ocean_products=0, specification_sha256=digest(spec_path),
                  producer_sha256=spec["producer_sha256"], scope=spec["scope"], seconds=time.monotonic() - started)
    save(ROOT / f"{PREFIX}-decision.json", result)


if __name__ == "__main__":
    main()
