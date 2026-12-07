"""Reconstruct ice masks and surface fluxes in the replayed grid trajectories."""

import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
output = root / "fixed-grid-ice-gate-verification.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"]
    return Path(item["path"])


path = root / "fixed-grid-ice-gate-probe-gpu/result.json"
report = json.loads(path.read_text())
guard_path = root / "fixed-grid-ice-gate-probe-gpu-guard.json"
guard = json.loads(guard_path.read_text())
assert report["status"] == "measured" and report["ice_activity_hypothesis_excluded"]
assert "status" not in guard and "stop_reason" not in guard
assert report["new_tangent_steps"] == 0 and report["ordinary_calls"] == 3
assert report["new_forward_steps"] == 90 and "runtime_override" not in report
checked(report["producer"])
parent = json.loads(checked(report["parent"]).read_text())
parent_spec = json.loads(checked(parent["specification"]).read_text())
reference = json.loads(checked(parent_spec["reference"]).read_text())
one_day = json.loads(checked(reference["parent"]).read_text())
native = json.loads(checked(one_day["parent"]).read_text())
with zipfile.ZipFile(report["provenance"]["source_snapshot"]) as archive:
    for name, digest in report["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        assert ref(name)["sha256"] == digest
with np.load(checked(native["reference_state"])) as archive:
    mask = archive["maskT"][..., -1]
    monthly_data = {name: archive[name] for name in ("qnet", "qnec", "sst_clim", "sss_clim")}
phase = np.arange(30) / 30
index = np.floor(phase).astype(int)
fraction = (phase - index)[:, None, None]
monthly = {name: ((1 - fraction) * np.moveaxis(values[..., index], -1, 0)
                  + fraction * np.moveaxis(values[..., (index + 1) % 12], -1, 0))
           for name, values in monthly_data.items()}
samples, baseline_masks = [], None
for row in report["trajectories"]:
    with np.load(checked(row["arrays"])) as archive:
        temperature, salinity = archive["temperature"], archive["salinity"]
        heat = (monthly["qnet"] + monthly["qnec"] * (monthly["sst_clim"] - temperature)) * mask
        ice = (temperature * mask < -1.8) & (heat < 0)
        assert np.array_equal(ice, archive["used_masks"]) and np.array_equal(ice, archive["legacy_masks"])
        expected_heat = np.where(ice, 0, heat / (3991.86795711963 * parent["settings"]["rho_0"]))
        expected_salt = np.where(ice, 0, 50 / (30 * 86400) * (monthly["sss_clim"] - salinity) * mask)
        heat_error = float(np.max(abs(archive["heat_flux"] - expected_heat)) / np.max(abs(expected_heat)))
        salt_error = float(np.max(abs(archive["salt_flux"] - expected_salt)) / np.max(abs(expected_salt)))
        assert max(heat_error, salt_error) <= 1e-12
        if baseline_masks is None:
            baseline_masks = ice
        assert np.array_equal(ice, baseline_masks)
        expected = next(old for old in parent["evaluations"] if abs(old["coordinate"] - row["coordinate"]) < 1e-14)
        assert np.array_equal(archive["profiles"], expected["profiles"])
        samples.append(dict(coordinate=row["coordinate"], active_ice_cell_steps=int(ice.sum()),
                            changed_ice_cell_steps=int(np.sum(ice != baseline_masks)),
                            reconstructed_heat_flux_relative_error=heat_error,
                            reconstructed_salt_flux_relative_error=salt_error))
assert len(samples) == 3
result = dict(status="passed", producer=ref(__file__), parents=[ref(path), ref(guard_path)], samples=samples,
              ice_switching_excluded_for_tested_pair=True, conditional_model_executed=False,
              physical_change_adopted=False, original_grid_admission_passes=False,
              resource_budget=guard["resource_budget"], seconds=time.perf_counter() - started, new_ocean_steps=0,
              scope="Independent NumPy forcing-law reconstruction confirms identical full-domain masks over all thirty steps for alpha=0.05 and alpha +/-0.001. All replayed profiles are bitwise identical to the failed admission. Ice switching cannot explain that tested finite-difference failure. No conclusion about other scales or ice configurations, no frozen-mask experiment and no grid fitting follows.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status="passed", samples=samples)))
