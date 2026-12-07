"""Screen preserved annual TKE states before selecting a noisy prediction model."""

import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np


root = Path(__file__).resolve().parent
output = root / "annual-physics-screen.json"
assert not output.exists()
started = time.perf_counter()
parent_path = root / "public-tke-annual-parity/result.json"
parent = json.loads(parent_path.read_text())
assert parent["status"] == "passed"


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


differences = []
with zipfile.ZipFile(parent["provenance"]["source_snapshot"]) as archive:
    for name, digest in parent["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        if ref(name)["sha256"] != digest:
            differences.append(name)
samples = []
for case in parent["cases"]:
    assert case["status"] == "passed"
    for stage, item in (("prepared", case["preparation"]["reference"]),
                        ("annual_endpoint", case["terminal_snapshot"])):
        assert ref(item["path"])["sha256"] == item["sha256"]
        with np.load(item["path"]) as state:
            energy = state["tke"][2:-2, 2:-2, :, int(state["tau"])]
            width = state["dzw"].copy()
            width[-1] *= 0.5
            weight = state["area_t"][2:-2, 2:-2, None] * width * state["maskW"][2:-2, 2:-2]
            wet = weight > 0
            assert np.isfinite(energy[wet]).all()
            total = np.sum(weight, dtype=np.longdouble)
            positive = np.sum(weight * np.maximum(energy, 0), dtype=np.longdouble)
            deficit = np.sum(weight * np.maximum(-energy, 0), dtype=np.longdouble)
            samples.append(dict(
                policy=case["config"]["tke_policy"], stage=stage, state=ref(item["path"]),
                minimum_specific_energy=float(energy[wet].min()),
                maximum_specific_energy=float(energy[wet].max()),
                negative_volume_fraction=float(np.sum(weight * (energy < 0), dtype=np.longdouble) / total),
                positive_volume_integral=float(positive), negative_volume_integral=float(deficit),
                deficit_to_positive_ratio=float(deficit / positive),
                signed_volume_mean=float((positive - deficit) / total),
                nonnegative_energy_gate_passes=bool(np.all(energy[wet] >= 0)),
            ))
assert all(not sample["nonnegative_energy_gate_passes"] for sample in samples)
report = dict(
    status="passed", producer=ref(__file__), parent=ref(parent_path),
    source_archive=ref(parent["provenance"]["source_snapshot"]), current_source_differences=differences,
    samples=samples, new_ocean_steps=0,
    decision="Do not reuse these default or positive-diffusion annual states as a physically admissible turbulent-energy model for the noisy pilot. Use a separately specified prescribed-positive-mixing model, with fresh preparation and full annual numerical validation, or defer at its stopping gate.",
    scope="Historical saved-state sign and W-volume accounting, verified against the archived annual parity sources. No claim of total energy closure, no clipping or replacement of a saved state, and no current-source trajectory reuse.",
    seconds=time.perf_counter() - started,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps([dict(policy=x["policy"], stage=x["stage"], minimum=x["minimum_specific_energy"],
                       negative_fraction=x["negative_volume_fraction"], deficit_ratio=x["deficit_to_positive_ratio"])
                  for x in samples]))
