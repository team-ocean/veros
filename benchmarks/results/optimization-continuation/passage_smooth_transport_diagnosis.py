"""Decompose saved passage transport, vertical shear and surface storage."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "passage-smooth-transport-diagnosis-specification.json"
OUTPUT = ROOT / "passage-smooth-transport-diagnosis.json"
LD = np.longdouble


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def flux(velocity, area):
    east = np.sum(np.maximum(velocity, 0) * area, dtype=LD) / 1e6
    west = np.sum(np.maximum(-velocity, 0) * area, dtype=LD) / 1e6
    return dict(eastward_sv=float(east), westward_sv=float(west), net_sv=float(east - west),
                paired_sv=float(min(east, west)), absolute_flux_sv=float(east + west))


def depth_mean(values, area):
    denominator = np.sum(area, axis=1, keepdims=True)
    return np.sum(values * area, axis=1, keepdims=True) / np.where(denominator > 0, denominator, 1)


def analyze_run(row, label):
    horizontal = row["horizontal_refinement"]
    with np.load(checked(row["initial"])) as initial, np.load(checked(row["endpoint"])) as final:
        tau, previous = int(final["tau"]), int(final["taum1"])
        face = 6 * horizontal + 1
        area = (final["dyt"][2:-2, None] * final["dzt"] * final["hfacU"][face, 2:-2]).astype(LD)
        velocity = final["u"][face, 2:-2, :, tau].astype(LD)
        full = flux(velocity, area)
        np.testing.assert_allclose([full[key] for key in ("eastward_sv", "westward_sv", "net_sv", "paired_sv")],
                                   np.asarray(row["flow_sv"])[[0, 1, 2, 3]], rtol=1e-12, atol=1e-12)
        assert abs(full["paired_sv"] - (full["absolute_flux_sv"] - abs(full["net_sv"])) / 2) <= 1e-12
        mean_column = depth_mean(velocity, area)
        shear = velocity - mean_column
        section_mean = np.sum(velocity * area) / np.sum(area)
        west = (slice(2, 6 * horizontal + 2), slice(2, -2))
        surface_weight = final["area_t"][west].astype(LD) * final["maskT"][west + (-1,)]
        surface_change = (final["psi"][west + (tau,)].astype(LD)
                          - initial["psi"][west + (int(initial["tau"]),)].astype(LD)) / LD("9.81")
        west_storage_m3 = np.sum(surface_weight * surface_change)
        storage_rate_sv = np.sum(surface_weight * (final["psi"][west + (tau,)].astype(LD)
                               - final["psi"][west + (previous,)].astype(LD)) / LD("9.81") / LD(row["dt_seconds"])) / 1e6
        np.testing.assert_allclose(storage_rate_sv, row["flow_sv"][4], rtol=1e-12, atol=1e-12)
        assert abs(storage_rate_sv + full["net_sv"]) <= 1e-5 * max(full["eastward_sv"], full["westward_sv"], abs(storage_rate_sv), 1e-6)
        surface_acceleration = -(final["psi"][face + 1, 2:-2, tau] - final["psi"][face, 2:-2, tau]).astype(LD)[:, None] / LD(final["dxu"][face])
        observed_acceleration = (velocity - final["u"][face, 2:-2, :, previous].astype(LD)) / LD(row["dt_seconds"])
        ab = LD(str(row["settings"]["AB_eps"]))
        ab_acceleration = ((LD("1.5") + ab) * final["du"][face, 2:-2, :, previous].astype(LD)
                          - (LD("0.5") + ab) * final["du"][face, 2:-2, :, int(final["taup1"])].astype(LD))
        mixing_acceleration = final["du_mix"][face, 2:-2].astype(LD)
        predicted_acceleration = (ab_acceleration + mixing_acceleration + surface_acceleration) * final["maskU"][face, 2:-2]
        np.testing.assert_allclose(observed_acceleration, predicted_acceleration, rtol=1e-10, atol=1e-12)
        minimum_fraction = float(np.min(final["hfacT"][final["maskT"]]))
        whole_cells = bool(np.array_equal(final["hfacT"], final["maskT"].astype(float)))
        summary = dict(label=label, horizontal_refinement=horizontal, vertical_refinement=row["vertical_refinement"],
            dt_seconds=row["dt_seconds"], initial=row["initial"], endpoint=row["endpoint"], full=full,
            section_area_m2=float(np.sum(area)), minimum_wet_fraction=minimum_fraction,
            all_wet_cells_whole=whole_cells,
            section_mean_velocity_m_s=float(section_mean),
            zero_global_net_velocity_diagnostic=flux(velocity - section_mean, area),
            vertical_shear_velocity_diagnostic=flux(shear, area),
            depth_mean_velocity_diagnostic=flux(mean_column, area),
            west_surface_volume_change_m3=float(west_storage_m3),
            endpoint_storage_rate_sv=float(storage_rate_sv),
            surface_storage_balance_residual_sv=float(storage_rate_sv + full["net_sv"]),
            last_step_momentum=dict(
                maximum_reconstruction_error_m_s2=float(np.max(abs(observed_acceleration - predicted_acceleration))),
                mean_actual_acceleration_m_s2=float(np.sum(observed_acceleration * area) / np.sum(area)),
                mean_surface_pressure_acceleration_m_s2=float(np.sum(surface_acceleration * area) / np.sum(area)),
                mean_AB_internal_acceleration_m_s2=float(np.sum(ab_acceleration * area) / np.sum(area)),
                mean_mixing_acceleration_m_s2=float(np.sum(mixing_acceleration * area) / np.sum(area))))
        if "hydrostatic" in row:
            with np.load(checked(row["hydrostatic"])) as hydro:
                force = hydro["du"][face, 2:-2, :, int(initial["tau"])].astype(LD)
                mean_force = depth_mean(force, area)
                force_shear = force - mean_force
                summary["initial_hydrostatic_force"] = dict(source=row["hydrostatic"],
                    weighted_mean_acceleration_m_s2=float(np.sum(force * area) / np.sum(area)),
                    vertical_shear_RMS_m_s2=float(np.sqrt(np.sum(force_shear**2 * area) / np.sum(area))),
                    depth_mean_RMS_m_s2=float(np.sqrt(np.sum(mean_force**2 * area) / np.sum(area))))
        samples = np.asarray([sample["flow_sv"] for sample in row["samples"]], dtype=LD)
        if samples.shape[0] == 192:
            np.testing.assert_allclose(samples[:, 3], (samples[:, 0] + samples[:, 1] - abs(samples[:, 2])) / 2, rtol=1e-12, atol=1e-12)
            net_integral = np.sum(samples[:, 2]) * LD(row["dt_seconds"]) * 1e6
            np.testing.assert_allclose(net_integral, -west_storage_m3, rtol=1e-10, atol=1e-5)
            summary["time_windows"] = []
            for start in (0, 96, 144):
                values = samples[start:]
                summary["time_windows"].append(dict(start_hour=start * row["dt_seconds"] / 3600, end_hour=4.,
                    mean_eastward_sv=float(values[:, 0].mean()), mean_westward_sv=float(values[:, 1].mean()),
                    mean_paired_sv=float(values[:, 3].mean()), mean_absolute_net_sv=float(abs(values[:, 2]).mean()),
                    mean_net_sv=float(values[:, 2].mean())))
            summary["integrated_net_plus_west_storage_m3"] = float(net_integral + west_storage_m3)
            net = np.asarray(samples[:, 2], dtype=float)
            coefficients = np.fft.rfft(net - net.mean())
            dominant = 1 + int(np.argmax(abs(coefficients[1:])))
            summary["net_transport_descriptive_spectrum"] = dict(
                largest_nonzero_DFT_bin=dominant, period_seconds=192 * row["dt_seconds"] / dominant,
                record_seconds=192 * row["dt_seconds"],
                warning="Single finite transient record, not a stationary frequency or a fitted wave model.")
        return summary, velocity, area, mean_column


def compare(coarse, fine, coarse_velocity, fine_velocity, coarse_area, fine_area):
    assert fine_velocity.shape[0] == 2 * coarse_velocity.shape[0]
    fine_weights = fine_area.reshape(coarse_area.shape[0], 2, coarse_area.shape[1])
    np.testing.assert_allclose(fine_weights.sum(axis=1), coarse_area, rtol=0, atol=1e-12)
    fine_means = np.sum(fine_velocity.reshape(fine_weights.shape) * fine_weights, axis=1) / np.where(coarse_area > 0, coarse_area, 1)
    fine_aggregated = flux(fine_means, coarse_area)
    delta = fine_means - coarse_velocity
    delta_mean = depth_mean(delta, coarse_area)
    delta_shear = delta - delta_mean
    total_square = np.sum(delta**2 * coarse_area)
    mean_square = np.sum(delta_mean**2 * coarse_area)
    shear_square = np.sum(delta_shear**2 * coarse_area)
    np.testing.assert_allclose(mean_square + shear_square, total_square, rtol=1e-12, atol=1e-15)
    gross_contribution = (fine["full"]["absolute_flux_sv"] - coarse["full"]["absolute_flux_sv"]) / 2
    net_contribution = -(abs(fine["full"]["net_sv"]) - abs(coarse["full"]["net_sv"])) / 2
    difference = fine["full"]["paired_sv"] - coarse["full"]["paired_sv"]
    np.testing.assert_allclose(gross_contribution + net_contribution, difference, rtol=1e-12, atol=1e-12)
    return dict(paired_fine_minus_coarse_sv=difference,
        exact_gross_flux_term_sv=gross_contribution, exact_absolute_net_term_sv=net_contribution,
        gross_term_fraction=gross_contribution / difference, absolute_net_term_fraction=net_contribution / difference,
        fine_conservatively_aggregated_to_coarse_y=fine_aggregated,
        fine_unresolved_y_sign_cancellation_sv=fine["full"]["paired_sv"] - fine_aggregated["paired_sv"],
        vertical_depth_mean_fraction_of_weighted_velocity_difference_square=float(mean_square / total_square),
        vertical_shear_fraction_of_weighted_velocity_difference_square=float(shear_square / total_square),
        coarse_plus_fine_depth_mean_difference_diagnostic=flux(coarse_velocity + delta_mean, coarse_area),
        coarse_plus_fine_shear_difference_diagnostic=flux(coarse_velocity + delta_shear, coarse_area),
        limitation="Exact velocity/transport decompositions, not causal interventions. Absolute-value fluxes are nonlinear; diagnostic changes do not add.")


def main():
    started = time.perf_counter()
    spec = json.loads(SPEC_PATH.read_text())
    smooth = json.loads(checked(spec["smooth_report"]).read_text())
    axes = json.loads(checked(spec["axis_report"]).read_text())
    checked(spec["smooth_verification"])
    checked(spec["axis_verification"])
    assert smooth["status"] == axes["status"] == "measured"
    sources = [ref(path) for path in spec["read_only_source_paths"]]
    samples, fields = {}, {}
    for family, report in (("smooth", smooth), ("sharp", axes)):
        for horizontal in (2, 4):
            row = next(row for row in report["runs"] if row["horizontal_refinement"] == horizontal and row["vertical_refinement"] == 2)
            label = f"{family}-h{horizontal}"
            summary, velocity, area, mean = analyze_run(row, label)
            samples[label] = summary
            fields[label] = velocity, area
    comparisons = {}
    for family in ("smooth", "sharp"):
        coarse, fine = (samples[f"{family}-h{horizontal}"] for horizontal in (2, 4))
        cu, ca = fields[f"{family}-h2"]
        fu, fa = fields[f"{family}-h4"]
        comparisons[family] = compare(coarse, fine, cu, fu, ca, fa)
    smooth_history = [np.asarray(row["samples"][index]["flow_sv"], dtype=float)
        for index in range(192) for row in smooth["runs"]]
    history = np.asarray(smooth_history).reshape(192, 2, 5)
    temporal = []
    for start in (0, 96, 144):
        means = history[start:, :, [0, 1, 3]].mean(axis=0)
        temporal.append(dict(start_hour=start * 75 / 3600, end_hour=4.,
            relative_E_W_paired_differences=abs((means[0] - means[1]) / means[1]).tolist(),
            endpoint_acceptance_changed=False))
    output = dict(status="verified", version=1, producer=ref(__file__), specification=ref(SPEC_PATH),
        parents=[spec[key] for key in ("smooth_report", "smooth_verification", "axis_report", "axis_verification")],
        sources=sources, runs=list(samples.values()), endpoint_decompositions=comparisons,
        descriptive_time_window_comparisons=temporal, original_smooth_ten_percent_gate=False,
        original_failures_retained=True, model_calls=0, AD_calls=0, seconds=time.perf_counter() - started,
        scope="Saved-array geometry, transport, weighted vertical projection and free-surface storage identities. No new ocean integration, changed forcing, optimizer or continuum claim. Initial-force data and final state histories cannot provide a complete time-dependent momentum budget.")
    assert not OUTPUT.exists()
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(dict(status=output["status"], seconds=output["seconds"], endpoint_decompositions=comparisons)))


if __name__ == "__main__":
    main()
