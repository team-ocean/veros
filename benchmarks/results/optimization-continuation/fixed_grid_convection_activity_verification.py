"""Independently reconstruct saved convective activity and coefficient jumps."""

import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
started = time.perf_counter()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


path = root / "fixed-grid-convection-activity-gpu/result.json"
report = json.loads(path.read_text())
guard_path = root / "fixed-grid-convection-activity-gpu-guard.json"
guard = json.loads(guard_path.read_text())
assert report["status"] == "measured"
assert "stop_reason" not in guard and "status" not in guard
assert report["new_forward_steps"] == 90 and report["new_AD_calls"] == 0
assert not report["ablation_performed"] and not report["physical_change_adopted"]
checked(report["producer"])
checked(report["specification"])
parent = json.loads(checked(report["parent"]).read_text())
with zipfile.ZipFile(report["provenance"]["source_snapshot"]) as archive:
    for name, digest in report["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
baseline, samples = None, []
for row in report["trajectories"]:
    with np.load(checked(row["arrays"])) as archive:
        nsqr, wet = archive["Nsqr"], archive["wet_maskW"].astype(bool)
        masks = (nsqr < 0) & wet
        expected = np.where(nsqr < 0, 1.0, parent["settings"]["kappaH_0"])
        assert np.array_equal(archive["active_convective_mask"], masks)
        assert np.array_equal(archive["output_kappaH"], expected)
        assert np.array_equal(archive["pre_step_time"], np.arange(30) * 86400)
        assert np.array_equal(archive["pre_step_tau"], np.array([1, 2, 0] * 10))
        original = next(item for item in parent["evaluations"] if abs(item["coordinate"] - row["coordinate"]) < 1e-14)
        assert np.array_equal(archive["profiles"], original["profiles"])
        if baseline is None:
            baseline = dict(Nsqr=nsqr.copy(), mask=masks.copy(), kappa=expected.copy())
        changed = (masks != baseline["mask"])[:, 2:-2, 2:-2, :-1]
        per_step = changed.sum(axis=(1, 2, 3))
        first = None
        if per_step.any():
            day = int(np.flatnonzero(per_step)[0])
            i, j, k = (int(value) for value in np.argwhere(changed[day])[0])
            i, j = i + 2, j + 2
            index = (day, i, j, k)
            first = dict(step_number=day + 1, input_day=day, halo_inclusive_index=[i, j, k],
                baseline_Nsqr=float(baseline["Nsqr"][index]), changed_Nsqr=float(nsqr[index]),
                baseline_kappaH=float(baseline["kappa"][index]), changed_kappaH=float(expected[index]))
        sample = dict(label=row["label"], coordinate=row["coordinate"], arrays=row["arrays"],
            full_coefficient_rule_bitwise=True, profiles_bitwise=True,
            per_step_changed_internal_interfaces=per_step.tolist(), changed_interface_steps=int(per_step.sum()),
            first_change=first)
        if row["label"] != "baseline":
            original = next(item for item in report["activity_differences"] if item["label"] == row["label"])
            for key in ("per_step_changed_internal_interfaces", "changed_interface_steps", "first_change"):
                assert sample[key] == original[key], key
        samples.append(sample)
result = dict(status="passed", producer=ref(__file__), parents=[ref(path), ref(guard_path)],
    samples=samples, new_ocean_steps=0, new_AD_calls=0, original_grid_admission_passes=False,
    mechanism_causally_identified=False, resource_budget=guard["resource_budget"],
    seconds=time.perf_counter() - started,
    scope="Independent saved-array reconstruction verifies exact input-slot timing, full native kappaH coefficients, bitwise profiles and 7/14 changed internal wet interface-steps. The measured 1-to-1e-5 switches are a candidate mechanism. No ablation or causal sufficiency result follows, and all original FD/Taylor failures remain failed.")
destination = root / "fixed-grid-convection-activity-verification.json"
assert not destination.exists()
destination.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status="passed", counts=[row["changed_interface_steps"] for row in samples])))
