"""Recheck the complete temporal evidence without importing a native producer."""

import json
from pathlib import Path
import time
import traceback

import numpy as np
from native_finite_energy_temporal_saved_v1 import ref, checked, auditor, accounting, allocation, gates

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "native-finite-energy-temporal-continuation-v1-specification.json"
SPEC = json.loads(SPEC_PATH.read_text())
STARTED = time.perf_counter()
report = dict(status="running", producer=ref(__file__), specification=ref(SPEC_PATH),
              model_calls=0, AD_calls=0, physical_pairs_checked=0, levels=[])


def close(first, second):
    if isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            close(first[key], second[key])
    elif isinstance(first, list):
        assert len(first) == len(second)
        for x, y in zip(first, second):
            close(x, y)
    elif isinstance(first, (int, float)) and not isinstance(first, bool):
        np.testing.assert_allclose(first, second, rtol=1e-12, atol=1e-10)
    else:
        assert first == second


try:
    checked(SPEC["saved_accounting"])
    parent_path = ROOT / "native-finite-energy-temporal-continuation-v1-cpu/result.json"
    report["parent"] = ref(parent_path)
    parent = json.loads(checked(report["parent"]).read_text())
    checked(parent["producer"])
    checked(parent["specification"])
    assert parent["status"] == "measured" and parent["native_steps_completed"] == 1728
    assert parent["combined_native_steps"] == 1792 and parent["AD_calls"] == 0
    pilot = json.loads(checked(SPEC["pilot"]).read_text())
    primal = json.loads(checked(SPEC["primal"]).read_text())
    old = next(row for row in primal["runs"] if row["label"] == "limited-1")
    checked(SPEC["policy"])
    for name, digest in pilot["provenance"]["source_sha256"].items():
        if name.startswith("veros/"):
            assert ref(ROOT.parents[2] / name)["sha256"] == digest
    allocations = []
    for level, count in zip(parent["levels"], (256, 512, 1024)):
        assert level["steps"] == count and level["dt_seconds"] == 3600 / count
        settings = level["settings"]
        for name, value in settings.items():
            if name not in ("dt_mom", "dt_tracer", "runlen"):
                assert value == pilot["settings"][name]
        with np.load(checked(level["initial"]), allow_pickle=False) as initial, np.load(checked(old["initial"]), allow_pickle=False) as original:
            for name in level["carry_schema"]["variables"]:
                assert np.array_equal(initial[name], original[name]), name
        scope = auditor(SPEC["physical_verification"], settings)
        rows = [json.loads(line) for line in checked(level["journal"]).read_text().splitlines()]
        assert len(rows) == count
        previous = level["initial"]
        for index, row in enumerate(rows):
            assert row["step"] == index + 1 and row["time_seconds"] == (index + 1) * 3600 / count
            # The pilot initial NPZ differs only in zip metadata; payloads must match.
            if index == 0 and count == 256:
                with np.load(checked(previous), allow_pickle=False) as a, np.load(checked(row["initial"]), allow_pickle=False) as b:
                    assert a.files == b.files
                    assert all(np.array_equal(a[name], b[name]) for name in a.files)
            else:
                assert row["initial"] == previous
            with np.load(checked(row["endpoint"]), allow_pickle=False) as endpoint:
                expected = set(level["carry_schema"]["variables"])
                expected |= {"diagnostic_" + diagnostic + "_" + name for diagnostic, fields in level["carry_schema"]["diagnostics"].items() for name in fields}
                expected |= {"carry_" + name for name in level["carry_schema"]["carry_flags"]}
                assert set(endpoint.files) == expected and all(np.isfinite(endpoint[name]).all() for name in endpoint.files)
                assert int(endpoint["carry_failure_code"]) == 0 and int(endpoint["carry_failed_iteration"]) == -1
                tau = int(endpoint["tau"])
                assert all(np.all(endpoint[name][..., tau] == 0) for name in ("u", "v", "w"))
            _, physical = scope["audit"](row["initial"], row["endpoint"], row["physical"]["label"], strict=False)
            close(physical, row["physical"])
            close(accounting(row["initial"], row["endpoint"], settings, scope), row["accounting"])
            previous = row["endpoint"]
            report["physical_pairs_checked"] += 1
        assert previous == level["final"]
        reconstructed = allocation(level["initial"], previous, rows, settings, scope)
        close(reconstructed, level["allocation"])
        allocations.append(reconstructed)
        report["levels"].append(dict(steps=count, allocation=reconstructed, all_full_carries_verified=True))
    old_scope = auditor(SPEC["physical_verification"], old["settings"])
    _, physical = old_scope["audit"](old["initial"], old["endpoint"], "preserved-hourly", strict=False)
    hourly = allocation(old["initial"], old["endpoint"], [dict(physical=physical,
        accounting=accounting(old["initial"], old["endpoint"], old["settings"], old_scope))], old["settings"], old_scope)
    close(hourly, parent["preserved_hourly"]["allocation"])
    report["temporal_gates"] = gates(allocations, hourly)
    close(report["temporal_gates"], parent["temporal_gates"])
    assert report["physical_pairs_checked"] == 1792
    report.update(status="verified", decision="Saved physical equations, allocation and unchanged temporal decision reproduced. A failed scientific gate remains failed; no model/AD call or new timestep was used.")
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
report["seconds"] = time.perf_counter() - STARTED
(ROOT / "native-finite-energy-temporal-continuation-v1-verification.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({name: report.get(name) for name in ("status", "seconds", "physical_pairs_checked", "error")}), flush=True)
