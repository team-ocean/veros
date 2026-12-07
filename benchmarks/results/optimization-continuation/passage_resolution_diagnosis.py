"""Reconstruct passage resolution signatures without advancing the model."""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DIRECTORY = Path(__file__).resolve().parent


def reference(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked_archive(item):
    assert reference(item["path"])["sha256"] == item["sha256"], item["path"]
    return np.load(item["path"], allow_pickle=False)


def physical_profile(archive, height_m=-100.0, northing_m=60_000.0):
    """Linearly interpolate physical cell-center values to one fixed section."""
    thickness = archive["dzt"] * archive["hfacT"]
    tops = -archive["ht"][..., None] + np.cumsum(thickness, axis=2)
    centers = tops - thickness / 2
    y = archive["yt"][2:-2]
    right = int(np.searchsorted(y, northing_m))
    left = right - 1
    weight = (northing_m - y[left]) / (y[right] - y[left])
    tau = int(archive["tau"])
    profile = []
    for x_index in range(2, archive["xt"].size - 2):
        values = []
        for y_index in (left + 2, right + 2):
            wet = archive["maskT"][x_index, y_index].astype(bool)
            assert centers[x_index, y_index, wet][0] <= height_m <= centers[x_index, y_index, wet][-1]
            values.append(np.interp(height_m, centers[x_index, y_index, wet],
                                    archive["temp"][x_index, y_index, wet, tau]))
        profile.append((1 - weight) * values[0] + weight * values[1])
    return np.asarray(profile)


def main():
    report_path = DIRECTORY / "passage-response-study-v2-gpu/result.json"
    source = json.loads(report_path.read_text())
    eos_path = ROOT / "veros/core/density/linear_eq.py"
    constants = {}
    for node in ast.parse(eos_path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                constants[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                pass
    beta = constants["betaT"]
    rows = []
    for run in source["runs"]:
        if run["label"] not in ("coarse-baseline", "coarse-half-dt", "refined-2", "refined-4"):
            continue
        initial, endpoint = checked_archive(run["initial"]), checked_archive(run["endpoint"])
        refinement, dt = run["refinement"], run["dt_seconds"]
        dx = float(initial["dxt"][2])
        elapsed = float(endpoint["time"] - initial["time"])
        assert elapsed == 14_400
        assert len(run["samples"]) * dt == elapsed
        tau = int(endpoint["tau"])
        entrance = 6 * refinement + 1
        area = endpoint["dyt"][2:-2, None] * endpoint["dzt"] * endpoint["hfacU"][entrance, 2:-2]
        velocity = endpoint["u"][entrance, 2:-2, :, tau]
        east = np.sum(np.maximum(velocity, 0) * area) / 1e6
        west = np.sum(np.maximum(-velocity, 0) * area) / 1e6
        np.testing.assert_allclose([east, west, min(east, west)], np.asarray(run["flow_sv"])[[0, 1, 3]],
                                   rtol=1e-14, atol=1e-14)
        max_u = float(np.max(abs(endpoint["u"][..., tau])))
        x = initial["xt"][2:-2]
        selected = (x >= 45_000) & (x <= 85_000)
        profile_before, profile_after = physical_profile(initial), physical_profile(endpoint)
        expected = 9.8 + np.where(x < 60_000, -0.5, np.where(x >= 70_000, 0.5, 0))
        np.testing.assert_allclose(profile_before, expected, rtol=0, atol=3e-14)
        rows.append(dict(
            label=run["label"], refinement=refinement, dx_m=dx, dt_seconds=dt,
            initial=run["initial"], endpoint=run["endpoint"],
            initial_fractional_cells=int(np.sum((initial["hfacT"] > 0) & (initial["hfacT"] < 1))),
            endpoint_eastward_sv=float(east), endpoint_westward_sv=float(west),
            endpoint_paired_exchange_sv=float(min(east, west)),
            endpoint_paired_exchange_times_dx_sv_m=float(min(east, west) * dx),
            endpoint_max_u_m_s=max_u, endpoint_max_u_times_dx_over_elapsed_m2_s2=max_u * dx / elapsed,
            startup_maximum_component_times_dx_over_dt_m2_s2=run["samples"][0]["maximum_speed_m_s"] * dx / dt,
            startup_eastward_exchange_sv=run["samples"][0]["flow_sv"][0],
            startup_eastward_exchange_times_dx_over_dt_sv_m_s=run["samples"][0]["flow_sv"][0] * dx / dt,
            sum_sampled_maximum_velocity_component_times_dt_m=sum(
                sample["maximum_speed_m_s"] * dt for sample in run["samples"]),
            physical_section=dict(height_m=-100, northing_m=60_000,
                                  x_m=x[selected].tolist(), initial_anomaly_k=(profile_before[selected] - 9.8).tolist(),
                                  endpoint_anomaly_k=(profile_after[selected] - 9.8).tolist(),
                                  interpretation="Interpolated center values, not a conservative reference projection or pure diffusion diagnostic."),
        ))
        initial.close()
        endpoint.close()
    gravity = source["runs"][0]["settings"]["grav"]
    stratification = float(np.sqrt(gravity * beta * .002))
    scales = []
    for depth in (175., 800.):
        speed = stratification * depth / np.pi
        scales.append(dict(depth_m=depth, approximate_first_mode_speed_m_s=speed,
                           approximate_four_hour_propagation_m=speed * 14_400))
    result = dict(
        status="reconstructed", producer=reference(__file__), parents=[reference(report_path)],
        sources=[reference(eos_path), reference(ROOT / "benchmarks/ad_demos/passage_response.py")],
        model_calls=0, derivative_products=0, original_criteria_changed=False, runs=rows,
        approximate_physical_scales=dict(
            assumptions="Linear EOS and imposed 0.002 K/m stratification; constant-N rigid-boundary first-mode estimate c=N*H/pi. These are scale estimates, not eigenmodes of the ridge geometry.",
            beta_temperature_per_k=beta, buoyancy_frequency_s_inverse=stratification, constant_N_modes=scales,
            half_kelvin_interface_pressure_jump_at_100m_m2_s2=gravity * beta * .5 * 100,
            reduced_gravity_half_kelvin_m_s2=gravity * beta * .5,
            reduced_gravity_175m_speed_m_s=float(np.sqrt(gravity * beta * .5 * 175)),
        ),
        interpretation=[
            "The original 2x and 4x realizations contain whole cells yet fail their spatial-refinement comparison. A coarse partial-cell rest defect cannot by itself account for that fine-pair failure.",
            "At four hours max u times dx divided by elapsed time is approximately constant across spatial grids, while paired exchange rises approximately with inverse dx. This is consistent with acceleration across an unresolved sharp initial pressure front; it does not identify a unique cause.",
            "The exact initial reservoir/ridge temperature steps remain apparent in saved physical-section profiles, with increasing endpoint modification in cells adjacent to both interfaces. Advection, vertical displacement and numerical mixing all contribute to these temperature changes, so they cannot be labeled numerical diffusion alone.",
            "Time halving on the coarse grid has much smaller effect than the spatial comparisons. Horizontal, vertical and bathymetric-resolution effects are confounded by the coupled spatial refinement.",
        ],
        conditional_next_experiment=dict(
            admission="Only if the separately verified pressure candidate retains the spatial failure.",
            hypothesis="Unresolved horizontal step adjustment rather than partial hydrostatic imbalance controls the remaining refinement dependence.",
            discriminating_comparison="Separate horizontal refinement from vertical refinement at a common timestep and fixed physical initial field; compare initial face pressure forces and four-hour transport. A separately versioned smooth-front physical initial condition can test front-width resolution, with its own inventory checks, but cannot promote the original discontinuous-front criteria.",
            resource_rule="Specify dimensions, measured cost, call and memory caps before any run. This report admits no new experiment or optimization.",
        ),
        scope="Saved-array and sample-history diagnosis only. No corrected trajectory, continuum transport, useful design optimum or original matrix completion is established.",
    )
    output = DIRECTORY / "passage-resolution-diagnosis.json"
    assert not output.exists()
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status=result["status"], output=str(output), runs=len(rows))))


if __name__ == "__main__":
    main()
