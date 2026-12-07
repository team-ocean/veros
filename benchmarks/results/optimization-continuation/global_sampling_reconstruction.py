"""Reconstruct calendar-matched drift from the saved global monthly series."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

root = Path(__file__).resolve().parent
output = root / "global-sampling-reconstruction.json"
assert not output.exists()
started = time.perf_counter()
path = root / "global-seasonal-monthly-deterministic-gpu/result.json"
parent = json.loads(path.read_text())
assert parent["status"] == "measured"
assert parent["instrumentation_endpoint_bitwise_equal"]
assert not parent["invariant_distribution_validated"]
years = np.array([row["year"] for row in parent["years"]])
np.testing.assert_array_equal(years, np.arange(21, 51))
raw = np.array([row["monthly_observations"] for row in parent["years"]])
assert raw.shape == (30, 12, 64) and np.isfinite(raw).all()
rows = []
for name, index in parent["observable_indices"].items():
    values = raw[..., index]
    recorded = parent["observables"][name]
    np.testing.assert_array_equal(values, recorded["monthly"])
    annual = values.mean(axis=1)
    np.testing.assert_array_equal(annual, recorded["annual"])
    split = float(annual[15:].mean() - annual[:15].mean())
    phase_splits = values[15:].mean(axis=0) - values[:15].mean(axis=0)
    assert np.isclose(split, recorded["split_drift"], rtol=1e-12, atol=1e-12)
    assert np.isclose(split, phase_splits.mean(), rtol=1e-12, atol=1e-12)
    assert not recorded["drift_screen_passed"]
    centered_time = years - years.mean()
    centered_value = annual - annual.mean()
    slope = float(centered_time @ centered_value / (centered_time @ centered_time))
    remainder = centered_value - slope * centered_time
    r_squared = float(1 - remainder @ remainder / (centered_value @ centered_value))
    rows.append(dict(
        observable=name, first_annual_mean=float(annual[0]), last_annual_mean=float(annual[-1]),
        split_mean_change=split, calendar_phase_split_range=[float(phase_splits.min()), float(phase_splits.max())],
        descriptive_annual_slope=slope, descriptive_linear_r_squared=r_squared,
        original_drift_screen_passed=False,
        stationary_effective_sample_size_validated=False,
    ))
report = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
    observables=rows, calendar_years=[21, 50], monthly_samples=360,
    new_ocean_steps=0, stationary_regime_established=False, completed_case=False,
    scope="Independent reconstruction of annual means and calendar-matched split drift from all saved monthly observations. Linear slopes and R-squared values describe these finite windows; they do not distinguish slow adjustment from low-frequency variability, validate stationary sampling errors, or prove absence of a stationary climate.",
    seconds=time.perf_counter() - started,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(rows))
