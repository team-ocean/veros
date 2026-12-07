"""Measure full-field secants in saved experimental one-year restarts."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

root = Path(__file__).resolve().parent
output = root / "tke-surface-constraint-failure-field-audit.json"
assert not output.exists()
started = time.perf_counter()
parent = root / "tke-surface-constraint-long/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "stopped_derivative_gate" and prior["stop_day"] == 1080
measurements = []
snapshots = []


def load(step, label):
    item = next(row for row in prior["state_snapshots"] if row["step"] == step and row["case"] == label)
    path = Path(item["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
    snapshots.append(item)
    with np.load(path) as archive:
        return {name: archive[name] for name in archive.files}


for step in (1080,):
    base = load(step, "base")
    row = dict(step=step, samples=[])
    for index, epsilon in enumerate((1e-5, 3e-6, 1e-6)):
        plus, minus = load(step, f"plus-{index}"), load(step, f"minus-{index}")
        fields = {}
        for name, mask in (("temp", "maskT"), ("salt", "maskT"), ("tke", "maskW"), ("eke", "maskW")):
            wet = base[mask][2:-2, 2:-2] > 0
            tangent = base["tangent_" + name][2:-2, 2:-2, :, int(base["tau"])][wet]
            secant = (plus[name][2:-2, 2:-2, :, int(plus["tau"])] - minus[name][2:-2, 2:-2, :, int(minus["tau"])]) / (
                2 * epsilon
            )
            error = float(np.linalg.norm(secant[wet] - tangent))
            norm = float(np.linalg.norm(tangent))
            fields[name] = dict(
                tangent_norm=norm,
                secant_norm=float(np.linalg.norm(secant[wet])),
                error_norm=error,
                relative_error=error / max(norm, 1e-30),
            )
        row["samples"].append(dict(epsilon=epsilon, fields=fields))
    measurements.append(row)
report = dict(
    status="measured",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    snapshots=snapshots,
    measurements=measurements,
    new_ocean_evaluations=0,
    scope="Independent full-field secants at the saved day-1080 scalar gate failure. Passing earlier scalar products "
    "does not imply full-state derivative agreement. These are diagnostics, not replacement scientific gates.",
    seconds=time.perf_counter() - started,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(status=report["status"], seconds=report["seconds"], terminal=measurements[-1])))
