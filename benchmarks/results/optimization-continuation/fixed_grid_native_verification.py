"""Independently integrate saved global profiles on fixed physical coordinates."""

import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
output = root / "fixed-grid-native-verification.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"]
    return Path(item["path"])


path = root / "fixed-grid-native-preflight-gpu/result.json"
parent = json.loads(path.read_text())
guard_path = root / "fixed-grid-native-preflight-gpu-guard.json"
guard = json.loads(guard_path.read_text())
assert parent["status"] == "passed" and "status" not in guard and "stop_reason" not in guard
checked(parent["producer"])
spec = json.loads(checked(parent["specification"]).read_text())
with zipfile.ZipFile(parent["provenance"]["source_snapshot"]) as archive:
    for name, digest in parent["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        assert ref(name)["sha256"] == digest


def regions(data):
    settings = parent["settings"]
    longitude = data["xu"][2:-2]
    latitude = data["yu"][2:-2]
    dx = data["dxt"][2:-2] / settings["degtom"]
    dy = data["dyt"][2:-2] / settings["degtom"]
    result = []
    for west, east, south, north in spec["regions_degrees"]:
        lon = np.array([sum(max(0., min(face, east + shift) - max(face - width, west + shift))
                            for shift in (-720., -360., 0., 360., 720.))
                        for face, width in zip(longitude, dx)])
        lat = np.array([max(0., np.sin(np.deg2rad(min(face, north)))
                           - np.sin(np.deg2rad(max(face - width, south))))
                        if min(face, north) > max(face - width, south) else 0.
                        for face, width in zip(latitude, dy)])
        result.append(settings["radius"]**2 * np.deg2rad(lon)[:, None] * lat[None, :])
    return np.array(result)


def profiles(data, areas):
    width = np.array(data["dzt"] * data["hfacT"][2:-2, 2:-2], dtype=np.longdouble)
    depth = width.sum(axis=2)
    lower = -depth[..., None] + np.cumsum(width, axis=2) - width
    result = []
    for name in ("temp", "salt"):
        average = np.array(data[name][2:-2, 2:-2, :, int(data["tau"])], dtype=np.longdouble)
        left, right = average[..., :-1], average[..., 1:]
        face = np.where(left * right > 0, np.sign(left) * np.minimum(
            (abs(left) + abs(right)) / 2, 1.5 * np.minimum(abs(left), abs(right))), 0)
        face = np.where(width[..., :-1] > 0, np.where(width[..., 1:] > 0, face, left), right)
        q0 = np.concatenate((average[..., :1], face), axis=2)
        q1 = np.concatenate((face, average[..., -1:]), axis=2)
        qm = 3 * average - q0 - q1
        bins = []
        for top, bottom in zip(spec["depth_edges_m"][:-1], spec["depth_edges_m"][1:]):
            denominator = np.where(width > 0, width, 1)
            a = np.clip((-bottom - lower) / denominator, 0, 1)
            b = np.clip((-top - lower) / denominator, 0, 1)
            integral = width * (q0 * (b - a) + (qm - q0) * (b*b - a*a)
                                + (q0 - 2*qm + q1) * (b*b*b - a*a*a) / 3)
            occupied = np.maximum(np.minimum(depth, bottom) - top, 0)
            volume = np.sum(areas * occupied[None, ...], axis=(1, 2), dtype=np.longdouble)
            inventory = np.sum(areas * np.sum(integral, axis=2)[None, ...], axis=(1, 2), dtype=np.longdouble)
            bins.append(inventory / volume)
        result.append(np.stack(bins, axis=-1))
    return np.array(result, dtype=float)


with np.load(checked(parent["reference_state"])) as archive:
    base = {name: archive[name] for name in archive.files}
area = regions(base)
with np.load(checked(parent["observation_geometry"])) as archive:
    np.testing.assert_allclose(area, archive["regions"], rtol=1e-12, atol=0.01)
    np.testing.assert_allclose(profiles(base, area), archive["baseline_profiles"], rtol=1e-12, atol=1e-10)
rows = []
for candidate in parent["candidates"]:
    with np.load(checked(candidate["state"])) as archive:
        state = {name: archive[name] for name in archive.files}
    for name in ("ht", "hu", "hv"):
        assert np.max(np.abs(state[name] - base[name])) <= 1e-9
    for name in ("kbot", "maskT", "maskU", "maskV"):
        assert np.array_equal(state[name], base[name])
    assert np.all(state["dzt"] > 0) and np.all(state["dzw"] > 0)
    assert abs(np.sum(state["dzt"]) - np.sum(base["dzt"])) <= 1e-10
    error = np.max(np.abs(profiles(state, area) - candidate["profiles"]))
    assert error <= 1e-10
    budgets = []
    for name, grid in (("temp", "T"), ("salt", "T"), ("dtemp", "T"), ("dsalt", "T"),
                       ("dHd", "T"), ("u", "U"), ("v", "V"), ("du", "U"), ("dv", "V")):
        integrals = []
        for data in (base, state):
            volume = data["area_" + grid.lower()][2:-2, 2:-2, None] * data["dzt"] * data["hfac" + grid][2:-2, 2:-2]
            integrals.append(np.einsum("ijk,ijkh->h", np.array(volume, dtype=np.longdouble),
                                      np.array(data[name][2:-2, 2:-2], dtype=np.longdouble)))
        residual = float(np.max(abs(integrals[1] - integrals[0]) / np.maximum(abs(integrals[0]), 1)))
        assert residual <= 1e-12
        budgets.append(residual)
    assert candidate["constant_profile_error"] <= 1e-10
    assert candidate["fixed_conductance_flux_relative_error"] <= 1e-12
    rows.append(dict(coordinate=candidate["coordinate"], independently_integrated_profile_error=float(error),
                     maximum_history_inventory_error=max(budgets)))
assert len(rows) == 6 and all(item["passed"] for item in parent["checks"])
for sample in parent["FD_samples"]:
    assert (sample["plus"] - sample["minus"]) / (2 * sample["epsilon"]) == sample["difference"]
    assert np.isclose(sample["difference"], sample["tangent"], rtol=2e-3, atol=1e-8)
log = root / "fixed-grid-observation-tests.log"
assert "3 passed in 7.88s" in log.read_text()
result = dict(status="passed", producer=ref(__file__), parents=[ref(path), ref(guard_path), ref(log)],
              unit_test_source=ref("test/fixed_grid_test.py"), candidates=rows, new_ocean_steps=0,
              resource_budget=guard["resource_budget"], seconds=time.perf_counter() - started,
              scope="Saved global geometries and all nine histories independently retain domain and inventories. NumPy long-double cell-by-cell polynomial quadrature and independently clipped spherical areas reproduce the JAX fixed-depth observations. Producer checks verify uniform-state flux and constant observations. This is a static native observation preflight, not an independently refined finite-horizon scientific result.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status="passed", candidates=rows, seconds=result["seconds"])))
