"""Measure the energy required to replace saved signed TKE by its positive part."""

from pathlib import Path
import hashlib
import json
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
output = root / "tke-admissibility-reconstruction.json"
assert not output.exists(), "Preserve earlier evidence"
started = time.perf_counter()
parent_path = root / "public-tke-ten-year-forward-comparison-current/result.json"
parent = json.loads(parent_path.read_text())
assert parent["status"] == "measured" and parent["all_sampled_budgets_pass"]


def reference(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=str(path), sha256=digest)


changed_sources = []
with zipfile.ZipFile(parent["provenance"]["source_snapshot"]) as archive:
    for name, digest in parent["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest, name
        if reference(Path(name))["sha256"] != digest:
            changed_sources.append(name)
rows = []
for sample in parent["comparisons"]:
    for policy, key in (("default", "production_state"), ("positive_diffusion", "candidate_state")):
        record = sample[key]
        assert reference(Path(record["path"]))["sha256"] == record["sha256"]
        with np.load(record["path"]) as state:
            tau = int(state["tau"])
            energy = state["tke"][2:-2, 2:-2, :, tau]
            width = state["dzw"].copy()
            width[-1] *= 0.5
            volume = state["area_t"][2:-2, 2:-2, None] * width * state["maskW"][2:-2, 2:-2]
            assert not parent["response_settings"]["enable_partial_cells"]
            wet = volume > 0
            assert np.isfinite(energy[wet]).all()
            positive = np.sum(volume * np.maximum(energy, 0), dtype=np.longdouble)
            deficit = np.sum(volume * np.maximum(-energy, 0), dtype=np.longdouble)
            signed = np.sum(volume * energy, dtype=np.longdouble)
            total_volume = np.sum(volume, dtype=np.longdouble)
            fraction = float(np.sum(volume * (energy < 0), dtype=np.longdouble) / total_volume)
            minimum = float(energy[wet].min())
            recorded = sample["fields"]["tke"]["states"][policy]
            assert np.isclose(fraction, recorded["negative_volume_fraction"], rtol=1e-14, atol=0)
            assert minimum == recorded["minimum"]
            assert np.isclose(float(signed), float(positive - deficit), rtol=1e-14, atol=0)
            assert positive > 0 and deficit > positive
            rho = parent["response_settings"]["rho_0"]
            rows.append(dict(
                step=sample["step"], policy=policy, state=record,
                minimum_specific_tke=minimum, negative_volume_fraction=fraction,
                positive_energy_joules=float(rho * positive),
                negative_energy_deficit_joules=float(rho * deficit),
                signed_energy_joules=float(rho * signed),
                signed_volume_mean=float(signed / total_volume),
                deficit_to_positive_energy=float(deficit / positive),
                instantaneous_clipping_energy_input_joules=float(rho * deficit),
                recorded_discrete_budget_passes=all(row["passed"] for row in sample["budgets"][policy].values()),
                literal_kinetic_energy_admissible=False,
            ))
report = dict(
    status="passed", producer=reference(Path(__file__).resolve()),
    parent=reference(parent_path), source_sha256={name: digest for name, digest in parent["provenance"]["source_sha256"].items() if name.startswith("veros/")},
    verified_historical_source_archive=reference(Path(parent["provenance"]["source_snapshot"])),
    current_source_differences=changed_sources,
    hypothesis="Negative stored TKE might be a negligible roundoff residue despite large affected volume.",
    discriminating_result="At every matched saved year, the integrated negative energy exceeds the positive energy under both policies. The signed global mean is negative. Roundoff and a literal nonnegative kinetic-energy interpretation are excluded for these states.",
    samples=rows, new_ocean_steps=0, production_change_adopted=False,
    scope="An independent historical saved-state energy-sign and positive-part reconstruction using the recorded W-volume quadrature and rho_0. The complete source archive is verified; current-source differences are explicit. Clipping input is an instantaneous accounting difference, not a simulated repair. This neither reconstructs total-ocean-energy closure nor determines the dynamical origin of the negative reservoir.",
    seconds=time.perf_counter() - started,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps([dict(step=row["step"], policy=row["policy"], mean=row["signed_volume_mean"], deficit_ratio=row["deficit_to_positive_energy"], clipping_joules=row["instantaneous_clipping_energy_input_joules"]) for row in rows]))
