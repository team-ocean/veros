"""Locate the saved experimental field failure and endpoint branch margins."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

root = Path(__file__).resolve().parent
output = root / "tke-surface-constraint-failure-localization.json"
assert not output.exists()
started = time.perf_counter()
parent = root / "tke-surface-constraint-long/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "stopped_derivative_gate" and prior["stop_day"] == 1080
references = []


def load(label):
    row = next(item for item in prior["state_snapshots"] if item["case"] == label)
    path = Path(row["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    references.append(row)
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


base, plus, minus = load("base"), load("plus-2"), load("minus-2")
locations = {}
for name, mask in (("temp", "maskT"), ("salt", "maskT"), ("tke", "maskW"), ("eke", "maskW")):
    tangent = base["tangent_" + name][2:-2, 2:-2, :, int(base["tau"])]
    secant = (plus[name][2:-2, 2:-2, :, int(plus["tau"])] - minus[name][2:-2, 2:-2, :, int(minus["tau"])]) / 2e-6
    wet = base[mask][2:-2, 2:-2] > 0
    index = np.unravel_index(np.argmax(abs(secant - tangent) * wet), tangent.shape)
    locations[name] = dict(
        interior_index=list(map(int, index)), tangent=float(tangent[index]), secant=float(secant[index])
    )
i, j, _ = locations["temp"]["interior_index"]
i, j = i + 2, j + 2
tau = int(base["tau"])
columns = {name: base[name][i, j, :, tau].tolist() for name in ("temp", "salt", "tke", "eke", "Nsqr")}
derivatives = {name: base["tangent_" + name][i, j, :, tau].tolist() for name in columns}
margins = []
for k in range(len(columns["tke"])):
    energy, derivative = columns["tke"][k], derivatives["tke"][k]
    if base["maskW"][i, j, k] and energy > 0 and derivative != 0:
        margins.append(
            dict(
                level=k,
                surface=False if k < len(columns["tke"]) - 1 else True,
                positive_energy=energy,
                derivative=derivative,
                linearized_zero_crossing_control_radius=abs(energy / derivative),
            )
        )
report = dict(
    status="measured",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    snapshots=references,
    epsilon=1e-6,
    worst_field_locations=locations,
    worst_temperature_column=columns,
    worst_temperature_column_tangent=derivatives,
    endpoint_positive_energy_margins=margins,
    new_ocean_evaluations=0,
    scope="Saved endpoint localization and linearized endpoint branch margins. These margins neither "
    "locate the first trajectory defect nor guarantee a usable finite-difference scale over the full horizon.",
    next_gate="Inspect the earlier growth into this interior column before another long model variant; "
    "the demonstrated surface correction alone does not resolve this derivative gate.",
    seconds=time.perf_counter() - started,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(status=report["status"], locations=locations, margins=margins, seconds=report["seconds"])))
