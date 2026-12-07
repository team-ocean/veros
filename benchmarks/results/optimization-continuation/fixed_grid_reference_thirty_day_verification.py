"""Verify the frozen thirty-day reference without another ocean calculation."""

import ast
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
output = root / "fixed-grid-reference-thirty-day-verification.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"]
    return Path(item["path"])


path = root / "fixed-grid-reference-thirty-day-gpu/result.json"
report = json.loads(path.read_text())
guard_path = root / "fixed-grid-reference-thirty-day-gpu-guard.json"
guard = json.loads(guard_path.read_text())
assert report["status"] == "passed" and "status" not in guard and "stop_reason" not in guard
checked(report["producer"])
spec = json.loads(checked(report["specification"]).read_text())
parent = json.loads(checked(report["parent"]).read_text())
proof = json.loads(checked(spec["reference_verification"]).read_text())
assert proof["status"] == "passed" and proof["one_day_scientific_gate_passes"]
assert report["completed_reference_steps"] == 58 and report["reused_reference_steps"] == 2
assert report["AD_calls"] == report["candidate_evaluations"] == 0
assert report["fine_settings"] == parent["fine_settings"]
with zipfile.ZipFile(report["provenance"]["source_snapshot"]) as archive:
    for name, digest in report["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        assert ref(name)["sha256"] == digest
oracle_path = root / "fixed_grid_native_verification.py"
oracle_proof = json.loads((root / "fixed-grid-native-verification.json").read_text())
assert ref(oracle_path) == oracle_proof["producer"]
functions = [node for node in ast.parse(oracle_path.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in ("regions", "profiles")]
namespace = dict(np=np, spec=spec, parent=dict(settings=report["fine_settings"]))
exec(compile(ast.Module(body=functions, type_ignores=[]), str(oracle_path), "exec"), namespace)
needed = {"dzt", "hfacT", "ht", "tau", "time", "itt", "temp", "salt", "xu", "yu", "dxt", "dyt",
          "cost", "maskT", "maskU", "maskV", "maskW", "u", "v", "w"}
settings = report["fine_settings"]
with np.load(checked(parent["fine_one_day"])) as archive:
    fixed_depth = archive["ht"]
samples = []
assert [row["step"] for row in report["CFL"]] == list(range(3, 61))
assert max(max(row["horizontal"], row["vertical"]) for row in report["CFL"]) <= 0.5
for sample in report["samples"]:
    with np.load(checked(sample["state"])) as archive:
        data = {name: archive[name] for name in needed}
    day = sample["day"]
    assert float(data["time"]) == day * 86400 == sample["actual_time_seconds"]
    assert int(data["itt"]) == day * 2
    profiles = namespace["profiles"](data, namespace["regions"](data))
    error = float(np.max(abs(profiles - sample["profiles"])))
    assert error <= 1e-10
    dt, tau = settings["dt_tracer"], int(data["tau"])
    u = np.max(abs(data["u"][2:-2, 2:-2, :, tau]) * data["maskU"][2:-2, 2:-2]
               / (data["cost"][None, 2:-2, None] * data["dxt"][2:-2, None, None]) * dt)
    v = np.max(abs(data["v"][2:-2, 2:-2, :, tau]) * data["maskV"][2:-2, 2:-2]
               / data["dyt"][None, 2:-2, None] * dt)
    width = data["dzt"] * np.where(data["maskT"][2:-2, 2:-2], data["hfacT"][2:-2, 2:-2], 1)
    w = np.max(abs(data["w"][2:-2, 2:-2, :, tau]) * data["maskW"][2:-2, 2:-2] / width * dt)
    row = next(row for row in report["CFL"] if row["step"] == 2 * day)
    assert np.isclose(max(u, v), row["horizontal"], rtol=1e-12, atol=1e-14)
    assert np.isclose(w, row["vertical"], rtol=1e-12, atol=1e-14)
    assert np.max(abs(data["ht"] - fixed_depth)) <= 1e-9
    assert np.all(np.isfinite(profiles))
    samples.append(dict(day=day, independently_integrated_profile_error=error,
                        horizontal_CFL=float(max(u, v)), vertical_CFL=float(w)))
assert [row["day"] for row in samples] == [10, 20, 30]
result = dict(status="passed", producer=ref(__file__), parents=[ref(path), ref(guard_path), ref(oracle_path)],
              reference_horizon_days=30, reused_prefix_steps=2, new_reference_steps=58,
              no_candidate_or_AD_reference_dependence=True, samples=samples,
              resource_budget=guard["resource_budget"], seconds=time.perf_counter() - started,
              new_ocean_steps=0, coarse_thirty_day_scientific_study_completed=False,
              scope="Independent fixed-region long-double profiles, clock/iteration and snapshot CFL reconstruction. All 58 reported per-step CFL screens pass. This validates the frozen reference dataset, not the missing coarse-grid objective, derivative or optimization result.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status="passed", samples=samples, seconds=result["seconds"])))
