"""Independently reconstruct the passage's geometry and finite-flow evidence."""

from pathlib import Path
import hashlib
import json
import time
import zipfile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

root = Path(__file__).resolve().parent
output = root / "passage-native-verification.json"
assert not output.exists()
started = time.perf_counter()
names = (
    "passage-native-preflight-v1/result.json", "passage-native-preflight-v1-guard.json",
    "passage-whole-forward-v1/result.json", "passage-whole-forward-v1-guard.json",
    "passage-rest-diagnosis-v1/result.json", "passage-rest-diagnosis-v1-guard.json",
)
geometry, geometry_guard, forward, forward_guard, rest, rest_guard = [json.loads((root / name).read_text()) for name in names]


def reference(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=str(path), sha256=digest)


def verify(item):
    assert reference(Path(item["path"]))["sha256"] == item["sha256"]


for report in (geometry, forward, rest):
    verify(report["producer"])
    with zipfile.ZipFile(report["provenance"]["source_snapshot"]) as archive:
        for name, digest in report["provenance"]["source_sha256"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
for guard in (geometry_guard, forward_guard, rest_guard):
    assert guard.get("status") is None and "stop_reason" not in guard
    assert guard["resource_budget"]["process_memory_mib"] == 384
    assert guard["resource_budget"]["available_reserve_mib"] == 1500
assert geometry["status"] == rest["status"] == "passed" and forward["status"] == "failed"
assert len(geometry["checks"]) == 32 and all(check["passed"] for check in geometry["checks"])
failed = [check["name"] for check in forward["checks"] if not check["passed"]]
assert failed == ["depth=300 contrast=0 step=16 resting velocities"]
assert all(check["passed"] for check in rest["checks"])

for sample in geometry["samples"]:
    verify(sample["arrays"])
    with np.load(sample["arrays"]["path"]) as a:
        wet = a["maskT"][2:-2, 2:-2, -1]
        edges = []
        for x in range(12):
            for y in range(12):
                for dx, dy, field in ((1, 0, "hu"), (0, 1, "hv")):
                    if x+dx < 12 and y+dy < 12 and a[field][x+2, y+2] > 0:
                        edges.append((x*12+y, (x+dx)*12+y+dy))
        i, j = np.asarray(edges).T
        graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(144, 144)).tocsr()
        _, labels = connected_components(graph, directed=False)
        count = np.unique(labels[wet.ravel()]).size
        assert count == sample["wet_components"] == (1 if sample["native_depth_m"] else 2)
        thickness = a["hfacT"][2:-2, 2:-2] * a["dzt"]
        volume = float(np.sum(a["area_t"][2:-2, 2:-2, None] * thickness))
        assert volume == sample["total_volume_m3"]
        area = a["dyt"][2:-2, None] * a["dzt"] * a["hfacU"][7, 2:-2]
        assert float(area.sum()) == sample["native_section_area_m2"] == 40_000 * sample["native_depth_m"]
        expected_volume = 132 * 1e8 * 800 + 4e8 * sample["native_depth_m"]
        assert volume == expected_volume
        assert np.all(a["hfacT"][a["maskT"]] >= 0.1)
        assert np.all(a["hfacT"] <= 1)
        if sample["realized"]:
            assert np.array_equal(a["hfacT"], a["maskT"].astype(float))


def flow(a):
    area = a["dyt"][2:-2, None] * a["dzt"] * a["maskU"][7, 2:-2]
    velocity = a["u"][7, 2:-2, :, int(a["tau"])]
    positive = float(np.sum(np.maximum(velocity, 0) * area))
    negative = float(np.sum(np.maximum(-velocity, 0) * area))
    return dict(eastward=positive, westward=negative, net=positive-negative, paired_exchange=min(positive,negative))


finite = []
for case in forward["cases"][:3]:
    verify(case["endpoint"])
    with np.load(case["endpoint"]["path"]) as a:
        actual = flow(a)
        assert actual == case["samples"][-1]["flow_m3_s"]
        volume = a["area_t"][2:-2, 2:-2, None] * a["maskT"][2:-2, 2:-2] * a["dzt"]
        for name in ("temp", "salt"):
            inventory = float(np.sum(a[name][2:-2, 2:-2, :, int(a["tau"])] * volume))
            drift = (inventory-case["initial_inventory"][name])/abs(case["initial_inventory"][name])
            assert abs(drift) < 1e-12
            assert drift == case["samples"][-1]["relative_inventory_drift"][name]
        previous, current = int(a["taum1"]), int(a["tau"])
        rate = float(np.sum(a["area_t"][2:8, 2:-2] * a["maskT"][2:8, 2:-2, -1]
                            * (a["psi"][2:8, 2:-2, current] - a["psi"][2:8, 2:-2, previous]) / 9.81 / 300))
        assert rate == case["samples"][-1]["west_surface_volume_rate_m3_s"]
        assert abs(rate + actual["net"]) <= 1e-5 * max(actual["eastward"], actual["westward"], abs(rate), 1)
        assert np.all(a["kappaH"] == 1e-4)
        finite.append(dict(depth_m=case["depth_m"], paired_exchange_sv=actual["paired_exchange"] / 1e6,
                           net_transport_sv=actual["net"] / 1e6, storage_balance_residual_m3_s=rate+actual["net"]))

for case in rest["cases"]:
    verify(case["endpoint"])
    with np.load(case["endpoint"]["path"]) as a:
        actual = flow(a)
        assert actual == case["samples"][-1]["flow_m3_s"]
        velocity = max(float(np.max(abs(a[name]))) for name in ("u", "v", "w"))
        assert velocity == case["samples"][-1]["maximum_velocity_m_s"]
        if case["uniform_temperature"] or case["diffusivity_m2_s"] == 0:
            assert velocity < 1e-12
        else:
            assert actual == forward["cases"][-1]["samples"][-1]["flow_m3_s"]

# Independently solve the first implicit diffusion update in the two depths.
changes = []
for layers in (6, 16):
    alpha = 1e-4 * 300 / 50**2
    operator = np.diag(np.full(layers, 1 + 2*alpha))
    operator[0, 0] -= alpha
    operator[-1, -1] -= alpha
    operator += np.diag(np.full(layers-1, -alpha), 1) + np.diag(np.full(layers-1, -alpha), -1)
    initial = 10 - 0.002 * (np.arange(layers)[::-1]+0.5) * 50
    changes.append(float(np.max(abs(np.linalg.solve(operator, initial)-initial))))
assert np.isclose(max(changes), rest["cases"][0]["samples"][0]["maximum_temperature_change_k"], rtol=0, atol=1e-12)

result = dict(status="passed", producer=reference(Path(__file__).resolve()), parents=[reference(root/name) for name in names],
              geometry_samples_verified=10, native_depth_responses=finite,
              independent_first_step_diffusion_change_k=max(changes),
              retained_failed_checks=failed, exact_rest_controls_verified=2,
              ordinary_worker_steps=160+112, derivative_products=0,
              original_program_passed=False, completed_matrix_case=False,
              scope="Independent geometry connectivity, native face area, finite endpoint exchange, tracer inventory and free-surface storage reconstruction. The original stratified-rest failure remains failed; source-bound ablations and an independent column solve support its mixing-driven explanation. No gradient, optimization or grid-accuracy result is established.",
              seconds=time.perf_counter()-started)
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key:value for key,value in result.items() if key not in ("parents", "producer", "scope")}))
