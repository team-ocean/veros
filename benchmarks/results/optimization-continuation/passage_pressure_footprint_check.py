"""Check staggered pressure-gradient restriction on a common wet support."""

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from passage_density_operator_partition_v3 import restrict_density
from passage_terminal_force_partition import hydrostatic_section, depth_mean

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "passage-pressure-footprint-specification-v1.json"
OUTPUT = ROOT / "passage-pressure-footprint-v1.json"
LD = np.longdouble


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def analytic_polynomials():
    records = []
    for degree in range(6):
        primitive = lambda x: Fraction(x ** (degree + 1), degree + 1)
        mean = lambda left, right: (primitive(right) - primitive(left)) / (right - left)
        fine = [(mean(face, face + 1) - mean(face - 1, face)) for face in (-1, 0, 1)]
        coarse = (mean(0, 2) - mean(-2, 0)) / 2
        filtered = (fine[0] + 2 * fine[1] + fine[2]) / 4
        point = Fraction(1 if degree == 1 else 0)
        ideal_dual_average = Fraction(1 ** degree - (-1) ** degree, 2)
        assert coarse == filtered
        assert fine[1] - coarse == -(fine[0] - 2 * fine[1] + fine[2]) / 4
        records.append(dict(degree=degree, coarse_T_average_difference=str(coarse),
            three_fine_face_binomial_average=str(filtered), same_x_face_fine_difference=str(fine[1]),
            exact_point_gradient=str(point), exact_coarse_dual_volume_average_gradient=str(ideal_dual_average)))
    return records


def modes(value, area):
    shear = value - depth_mean(value, area)
    return dict(full_RMS_m_s2=float(np.sqrt(np.sum(value**2 * area) / area.sum())),
                vertical_shear_RMS_m_s2=float(np.sqrt(np.sum(shear**2 * area) / area.sum())))


def main():
    started = time.perf_counter()
    spec = json.loads(SPEC_PATH.read_text())
    assert not OUTPUT.exists()
    result = dict(status="running", producer=ref(__file__), specification=ref(SPEC_PATH),
        analytic_polynomials=analytic_polynomials(), checks=[], families=[],
        model_calls=0, AD_calls=0, GPU_calls=0, original_failures_retained=True)

    def save():
        result["seconds"] = time.perf_counter() - started
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")

    def require(name, left, right):
        passed = bool(np.allclose(left, right, rtol=1e-10, atol=1e-12))
        result["checks"].append(dict(name=name, passed=passed,
            maximum_absolute_difference=float(np.max(abs(np.asarray(left) - np.asarray(right))))))
        save()
        assert passed, name

    save()
    try:
        for item in spec["source_dependencies"]:
            checked(item)
        prior = json.loads(checked(spec["density_partition"]).read_text())
        assert prior["status"] == "verified"
        for family, key in (("smooth", "smooth_report"), ("sharp", "axis_report")):
            report = json.loads(checked(spec[key]).read_text())
            rows = [next(row for row in report["runs"] if row["horizontal_refinement"] == h
                and row["vertical_refinement"] == 2) for h in (2, 4)]
            cfg = rows[0]["settings"]
            summaries, records = [], {}
            family_result = dict(family=family, records=summaries)
            result["families"].append(family_result)
            for name, snapshot, slot_name in (("initial", "initial", "tau"),
                ("preceding_terminal_input", "endpoint", "taup1"), ("last_terminal_input", "endpoint", "taum1")):
                with np.load(checked(rows[0][snapshot])) as coarse, np.load(checked(rows[1][snapshot])) as fine:
                    cs, fs = int(coarse[slot_name]), int(fine[slot_name])
                    cf, ff = 13, 25
                    area = (coarse["dyt"][2:-2, None] * coarse["dzt"] * coarse["hfacU"][cf, 2:-2]).astype(LD)
                    fine_area = (fine["dyt"][2:-2, None] * fine["dzt"] * fine["hfacU"][ff, 2:-2]).astype(LD)
                    weights = fine_area.reshape(area.shape[0], 2, area.shape[1])
                    assert np.array_equal(coarse["dzt"], fine["dzt"]) and np.array_equal(coarse["zw"], fine["zw"])
                    fine_forces = [hydrostatic_section(fine, fs, face, rows[1]["settings"]) for face in (ff - 1, ff, ff + 1)]
                    # Use the same target aperture at all three x faces. Neighbor
                    # U faces can extend deeper; their extra water is excluded.
                    for face in (ff - 1, ff, ff + 1):
                        assert np.all(fine["maskU"][face, 2:-2][fine_area > 0])
                        require(family + " common occupied vertical layer heights",
                            fine["hfacU"][face, 2:-2][fine_area > 0], np.ones(int(np.count_nonzero(fine_area))))
                    restrict = lambda force: np.sum(force.reshape(weights.shape) * weights, axis=1) / np.where(area > 0, area, 1)
                    left, center, right = (restrict(force) for force in fine_forces)
                    filtered = (left + 2 * center + right) / 4
                    mapped, inventory_error = restrict_density(coarse, fine, cs, fs)
                    coarse_cross = hydrostatic_section(mapped, cs, cf, cfg)
                    require(family + " " + name + " binomial pressure commutation", filtered, coarse_cross)
                    same_face_difference = center - coarse_cross
                    curvature = -(left - 2 * center + right) / 4
                    require(family + " " + name + " exact x-curvature identity", same_face_difference, curvature)
                    summaries.append(dict(record=name, common_aperture_area_m2=float(area.sum()),
                        density_restriction_inventory_relative_error=inventory_error,
                        same_x_face_minus_coarse_pressure=modes(same_face_difference, area),
                        common_support_binomial_commutation_residual=modes(filtered - coarse_cross, area),
                        quarter_fine_second_difference=modes(curvature, area)))
                    records[name] = dict(difference=same_face_difference, curvature=curvature,
                        residual=filtered - coarse_cross, area=area)
            ab = LD(str(cfg["AB_eps"]))
            combined = {key: (LD("1.5") + ab) * records["last_terminal_input"][key]
                - (LD("0.5") + ab) * records["preceding_terminal_input"][key] for key in ("difference", "curvature", "residual")}
            area = records["last_terminal_input"]["area"]
            require(family + " AB exact x-curvature identity", combined["difference"], combined["curvature"])
            family_result["AB_curvature"] = modes(combined["curvature"], area)
            family_result["AB_binomial_commutation_residual"] = modes(combined["residual"], area)
            prior_family = next(row for row in prior["families"] if row["family"] == family)
            for mode, metric in (("full", "full_RMS_m_s2"), ("vertical_shear", "vertical_shear_RMS_m_s2")):
                original = next(row for row in prior_family["AB_terminal_hydrostatic_partition"] if row["mode"] == mode)
                target = next(item for item in original["components"] if item["component"] == "same_restricted_field_operator")
                require(family + " " + mode + " previous same-field term replay", family_result["AB_curvature"][metric], target["weighted_RMS_m_s2"])
            save()
        result.update(status="verified", unique_operator_bug_identified=False,
            interpretation="The same-x-face restriction compares different horizontal numerical footprints. Three-face binomial restriction commutes with the coarse pressure stencil on this common wet support. The previous same-field term is exactly the fine force's local x curvature, not an independently established continuum error. Initial and terminal records remain distinct; no full-trajectory attribution follows.",
            physical_control_volume_caveat="The three-face binomial reference is an algebraic multigrid restriction. For cubic pressure, a gradient formed from tracer-cell pressure averages differs from both the exact point gradient and the exact coarse dual-volume average gradient by expected truncation terms. This check does not certify continuum accuracy, a particular U-variable interpretation, or energetic adoption.",
            original_smooth_transport_gate_passes=False)
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    finally:
        save()
    print(json.dumps(dict(status=result["status"], seconds=result["seconds"], families=result["families"])))


if __name__ == "__main__":
    main()
