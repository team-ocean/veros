"""Check current-slot TKE before the archived Newton line search."""

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

from prepared_linear_span_v1 import ROOT, SPEC, checked, read_ref, reconstruct


def main():
    started = time.monotonic()
    spec_path = ROOT / "prepared-linear-span-tke-v1-specification.json"
    output = ROOT / "prepared-linear-span-tke-v1.json"
    assert not output.exists()
    spec = json.loads(spec_path.read_text())
    bound = json.loads(checked(spec["span"], spec["span_sha256"]).read_text())
    assert bound["outcome"] == "candidate_below_gate"
    linear = json.loads(SPEC.read_text())
    _, _, pairs, fields = reconstruct(linear)
    parent = json.loads(checked(linear["parent"], linear["parent_sha256"]).read_text())
    assert "range(16)" in read_ref(parent["producer"]).read_text()
    provenance = parent["provenance"]
    with zipfile.ZipFile(provenance["source_snapshot"]) as archive:
        for name in ("veros/ocean_response.py", "veros/variables.py"):
            source = archive.read(name)
            assert hashlib.sha256(source).hexdigest() == provenance["source_sha256"][name]
        response = archive.read("veros/ocean_response.py").decode()
        variables = archive.read("veros/variables.py").decode()
    assert 'tke=1e-3' in response and 'tau=jnp.asarray(0' in response
    assert 'field.reshape(-1)[indices] / scale' in response
    assert 'W_GRID + TIMESTEPS' in variables.split('"tke": Variable(', 1)[1].split('),', 1)[0]
    assert 'TIMESTEPS = ("timesteps",)' in variables

    offset = 0
    for field in fields:
        count = field["coordinates"]
        if field["field"] == "tke":
            assert field["packing_verified"] and field["physical_scale"] == 1e-3
            break
        offset += count
    else:
        raise AssertionError("Archive lacks TKE")
    current_slot = slice(offset, offset + count, 3)
    with np.load(read_ref(parent["restart"]), allow_pickle=False) as saved:
        state = saved["state"][current_slot]
    coefficients = bound["primal_coefficients"]
    directions = [direction[current_slot] for direction, _ in pairs]
    step = sum(coef * d for coef, d in zip(coefficients, directions, strict=True))
    w = int(np.argmin(np.maximum(state, state + step)))
    exact_origin = Fraction(float(state[w]))
    exact_step = sum(Fraction(c) * Fraction(float(d[w])) for c, d in zip(coefficients, directions, strict=True))
    exact_maximum = max(exact_origin, exact_origin + exact_step)
    assert exact_maximum < 0

    trials = []
    for power in range(16):
        tke = (state + 2.0**-power * step) * field["physical_scale"]
        trials.append(dict(power=power, minimum=float(np.min(tke)), negative_current_entries=int(np.count_nonzero(tke < 0))))
    assert all(row["negative_current_entries"] for row in trials)
    result = dict(
        status="verified_negative_witness",
        units="m^2/s^2",
        checked_current_entries=len(state),
        original_current_minimum=float(np.min(state) * field["physical_scale"]),
        witness_packed_coordinate=offset + 3 * w,
        witness_original=float(exact_origin * Fraction(field["physical_scale"])),
        witness_full_step=float((exact_origin + exact_step) * Fraction(field["physical_scale"])),
        witness_upper_bound=float(exact_maximum * Fraction(field["physical_scale"])),
        all_armijo_multipliers_fail_current_tke=True,
        trials=trials,
        ordinary_maps=0,
        new_ocean_steps=0,
        seconds=time.monotonic() - started,
        producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        specification_sha256=hashlib.sha256(spec_path.read_bytes()).hexdigest(),
    )
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["status"], result["witness_upper_bound"], [trials[0], trials[-1]])


if __name__ == "__main__":
    main()
