"""Independent saved-array reconstruction for the smooth-front intervention."""

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent
LD = np.longdouble


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


NODES, WEIGHTS = (value.astype(LD) for value in np.polynomial.legendre.leggauss(8))


def integral(left, right):
    """Integrate physical anomaly using quadrature split at both ramp edges."""
    boundaries = sorted([LD(left), LD(right)] + [LD(x) for x in (45_000, 85_000) if left < x < right])
    total = LD(0)
    for lower, upper in zip(boundaries[:-1], boundaries[1:]):
        x = (lower + upper) / 2 + NODES * (upper - lower) / 2
        t = np.clip((x - 45_000) / 40_000, 0, 1)
        values = np.polynomial.polynomial.polyval(t, np.array([-.5, 0, 0, 10, -15, 6], dtype=LD))
        total += (upper - lower) / 2 * np.sum(WEIGHTS * values)
    return total


def main():
    report_path = ROOT / "passage-smooth-front-gpu/result.json"
    report = json.loads(report_path.read_text())
    assert report["status"] == "measured", report.get("error")
    specification = json.loads(checked(report["specification"]).read_text())
    checked(report["producer"])
    checked(specification["guard"])
    parent = json.loads(checked(specification["axis_report"]).read_text())
    checked(specification["axis_factory"])
    for item in (report["pressure_override"]["original"], report["pressure_override"]["override"],
                 report["pressure_override"]["installer"], report["pressure_override"]["helper"],
                 report["setup_transform"]["original"], report["setup_transform"]["variant"]):
        checked(item)
    with zipfile.ZipFile(report["provenance"]["source_snapshot"]) as archive:
        for name, digest in report["provenance"]["source_sha256"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest, name
    assert report["ordinary_steps"] == 384 and report["AD_calls"] == 0
    # Integrate the physical basin independently of its numerical cell count.
    physical_volume = LD(110_000) * 120_000 * 800 + LD(10_000) * 40_000 * 175
    second_depth_moment = LD(110_000) * 120_000 * 800**2 + LD(10_000) * 40_000 * 175**2
    anomaly_inventory = (integral(0, 60_000) + integral(70_000, 120_000)) * 120_000 * 800
    anomaly_inventory += integral(60_000, 70_000) * 40_000 * 175
    analytic_inventory = np.array([10 * physical_volume - LD("0.001") * second_depth_moment
                                   + anomaly_inventory, 35 * physical_volume], dtype=LD)
    np.testing.assert_allclose(analytic_inventory, [97_359_750_000_000., 372_050_000_000_000.], rtol=1e-16)
    summaries = []
    for row in report["runs"]:
        horizontal = row["horizontal_refinement"]
        assert horizontal in (2, 4) and row["vertical_refinement"] == 2 and row["dt_seconds"] == 75
        initial = np.load(checked(row["initial"]), allow_pickle=False)
        endpoint = np.load(checked(row["endpoint"]), allow_pickle=False)
        hydro = np.load(checked(row["hydrostatic"]), allow_pickle=False)
        tau, old = int(endpoint["tau"]), int(endpoint["taum1"])
        initial_tau = int(initial["tau"])
        assert float(endpoint["time"] - initial["time"]) == 14_400
        assert len(row["samples"]) == 192
        assert all(sample["CFL"] <= .5 and max(sample["inventory_relative_drift"]) <= 1e-12
                   for sample in row["samples"])
        for name in endpoint.files:
            assert np.isfinite(endpoint[name]).all(), name
        thickness = initial["dzt"].astype(LD) * initial["hfacT"].astype(LD)
        top = -initial["ht"].astype(LD)[..., None] + np.cumsum(thickness, axis=2)
        centers = top - thickness / 2
        anomaly = np.array([integral(x - dx / 2, x + dx / 2) / dx
                            for x, dx in zip(initial["xt"].astype(LD), initial["dxt"].astype(LD))], dtype=LD)
        expected_temp = (10 + anomaly[:, None, None] + LD("0.002") * centers) * initial["maskT"]
        temperature_error = float(np.max(abs(initial["temp"][2:-2, 2:-2]
                                             - expected_temp[2:-2, 2:-2, :, None])))
        assert temperature_error <= 5e-14
        volume = initial["area_t"].astype(LD)[..., None] * thickness
        inventories = np.array([np.sum((initial[name][..., initial_tau].astype(LD) * volume)[2:-2, 2:-2])
                                for name in ("temp", "salt")])
        np.testing.assert_allclose(inventories, analytic_inventory, rtol=1e-13)
        reference = next(item for item in parent["runs"] if item["horizontal_refinement"] == horizontal
                         and item["vertical_refinement"] == 2)
        np.testing.assert_allclose(inventories, reference["initial_inventory"], rtol=1e-13)
        with np.load(checked(reference["initial"]), allow_pickle=False) as sharp:
            for name in ("maskT", "maskU", "maskV", "hfacT", "hfacU", "hfacV", "ht", "hu", "hv",
                         "dxt", "dyt", "dzt", "xt", "yt", "zt", "zw", "salt", "u", "v", "w", "psi"):
                np.testing.assert_array_equal(initial[name], sharp[name])
        grav = LD(str(row["settings"]["grav"]))
        beta = LD("0.000167")
        hu = initial["dzt"].astype(LD) * initial["hfacU"].astype(LD)
        expected_du = np.zeros_like(hydro["du"], dtype=LD)
        depth_mean = hu[2:-2, 2:-2] / 2 - initial["zw"].astype(LD)
        expected_du[2:-2, 2:-2, :, initial_tau] = (
            grav * beta * (anomaly[3:-1] - anomaly[2:-2])[:, None, None] * depth_mean
            / initial["dxu"][2:-2, None, None].astype(LD) * initial["maskU"][2:-2, 2:-2])
        np.testing.assert_allclose(hydro["du"], expected_du, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(hydro["dv"], 0, rtol=0, atol=1e-12)
        force_error = float(np.max(abs(hydro["du"] - expected_du)))
        x_faces = initial["xu"][2:-2].astype(LD)
        t = (x_faces - 45_000) / 40_000
        analytic_gradient = np.where((t > 0) & (t < 1), 30 * t**2 * (t - 1)**2 / 40_000, 0)
        physical_force = (grav * beta * analytic_gradient[:, None, None] * depth_mean
                          * initial["maskU"][2:-2, 2:-2])
        force_difference = expected_du[2:-2, 2:-2, :, initial_tau] - physical_force
        force_l2_error = float(np.linalg.norm(force_difference.ravel()) / np.linalg.norm(physical_force.ravel()))
        end_inventory = np.array([np.sum((endpoint[name][..., tau].astype(LD) * volume)[2:-2, 2:-2])
                                 for name in ("temp", "salt")])
        np.testing.assert_allclose(end_inventory, inventories, rtol=1e-12)
        entrance = 6 * horizontal + 1
        area = endpoint["dyt"][2:-2, None].astype(LD) * endpoint["dzt"].astype(LD) * endpoint["hfacU"][entrance, 2:-2]
        velocity = endpoint["u"][entrance, 2:-2, :, tau].astype(LD)
        east = np.sum(np.maximum(velocity, 0) * area) / 1e6
        west = np.sum(np.maximum(-velocity, 0) * area) / 1e6
        west_slice = (slice(2, 6 * horizontal + 2), slice(2, -2))
        storage = np.sum(endpoint["area_t"][west_slice].astype(LD) * endpoint["maskT"][west_slice + (-1,)]
                         * (endpoint["psi"][west_slice + (tau,)].astype(LD)
                            - endpoint["psi"][west_slice + (old,)].astype(LD)) / grav / 75) / 1e6
        flow = np.array([east, west, east - west, min(east, west), storage], dtype=LD)
        np.testing.assert_allclose(flow, row["flow_sv"], rtol=1e-12, atol=1e-12)
        assert abs(flow[2] + flow[4]) <= 1e-5 * max(flow[0], flow[1], abs(flow[4]), LD("1e-6"))
        np.testing.assert_allclose(np.sum(area), 7e6, rtol=1e-14)
        np.testing.assert_allclose(np.sum(volume[2:-2, 2:-2]), physical_volume, rtol=1e-14)
        summaries.append(dict(horizontal_refinement=horizontal, paired_exchange_sv=float(flow[3]),
            eastward_sv=float(east), westward_sv=float(west), maximum_cell_average_error_k=temperature_error,
            initial_inventory=inventories.astype(float).tolist(), maximum_pressure_force_error_m_s2=force_error,
            initial_force_relative_l2_continuum_error=force_l2_error,
            endpoint_inventory_relative_drift=abs(end_inventory / inventories - 1).astype(float).tolist(),
            storage_balance_residual_sv=float(flow[2] + flow[4])))
        initial.close()
        endpoint.close()
        hydro.close()
    assert [row["horizontal_refinement"] for row in summaries] == [2, 4]
    left, right = (np.array([item["eastward_sv"], item["westward_sv"], item["paired_exchange_sv"]]) for item in summaries)
    errors = abs((left - right) / right)
    np.testing.assert_allclose(errors, report["smooth_front_relative_errors"], rtol=1e-12, atol=1e-14)
    passed = bool(np.all(errors <= .1))
    assert passed == report["smooth_front_ten_percent_screen"]
    result = dict(status="verified", producer=ref(__file__), parent=ref(report_path),
        guard=ref(ROOT / "passage-smooth-front-gpu-guard.json"), runs=summaries,
        analytic_physical_inventory=analytic_inventory.astype(float).tolist(),
        smooth_front_relative_errors=errors.tolist(), smooth_front_ten_percent_screen=passed,
        model_calls=0, AD_calls=0, original_failures_retained=True,
        decision="The independent reconstruction verifies only this explicitly revised physical initial field. Assess its measured horizontal sensitivity without promoting the original sharp-front criteria or claiming continuum transport. No optimization is admitted.")
    output = ROOT / "passage-smooth-front-verification.json"
    assert not output.exists()
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status=result["status"], smooth_pair_passed=passed)))


if __name__ == "__main__":
    main()
