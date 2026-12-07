"""Measure nonnegative-TKE feasibility along the saved steady preparation."""

from pathlib import Path
import time

import numpy as np

from published_directional_ordinary_v1 import read, write
from published_geometry_anchor_v1 import ROOT, sha256


PREFIX = "global-adjustment-preparation-tke-saved-v1"


def main():
    started = time.monotonic()
    spec = read(f"{PREFIX}-specification.json")
    assert sha256(Path(__file__)) == spec["producer_sha256"]
    refs = {group: read(ref["path"], ref["sha256"]) for group, ref in spec["inputs"].items()}
    phase = refs["phase"]
    prep = refs["preparation"]
    assert prep["initial_map_bitwise_repeatable"] and not prep["state_gate_passed"]
    assert phase["status"] == "independently_verified_phase_zero_global_adjustment_reference"
    path = ROOT / "global-adjustment-phase-zero-v2/phase-zero.npz"
    assert sha256(path) == phase["sources"][str(path.relative_to(ROOT))]
    with np.load(path, allow_pickle=False) as arrays:
        wet = arrays["mask_tke"][2:-2, 2:-2].astype(bool)
    assert 3 * wet.sum() == phase["fields"]["tke"]["active_coordinates"]
    fields = list(phase["fields"])
    widths = [phase["fields"][name]["coordinates"] for name in fields]
    i = fields.index("tke")
    offset = sum(widths[:i])
    extent = slice(offset, offset + widths[i])
    scale = spec["tke_scale"]
    assert widths[i] == 3 * wet.size
    rows = []
    always_negative = np.ones(wet.sum(), dtype=bool)
    trial_inputs = None
    for sample in prep["samples"]:
        ref = sample["packed_state"]
        payload = Path(ref["path"])
        assert sha256(payload) == ref["sha256"]
        with np.load(payload, allow_pickle=False) as data:
            state, mapped, control = (data[key] for key in ("state", "value", "inputs"))
        if trial_inputs is None:
            trial_inputs = control
        else:
            np.testing.assert_array_equal(control, trial_inputs)
        assert state.shape == mapped.shape == (sum(widths),)
        residual = np.abs(mapped - state)
        maximum = float(residual.max())
        assert maximum == sample["residual"]
        coordinate = int(residual.argmax())
        field = fields[int(np.searchsorted(np.cumsum(widths), coordinate, side="right"))]
        states = {}
        for label, full in (("prepared", state), ("mapped", mapped)):
            energy = full[extent].reshape(wet.shape + (3,))
            assert not np.any(energy[~wet])
            current = energy[..., 0][wet]
            states[label] = dict(
                negative=int(np.count_nonzero(current < 0)),
                minimum_tke=float(current.min() * scale),
                scaled_distance_to_nonnegative=float(max(0, -current.min())),
            )
            if label == "prepared":
                always_negative &= current < 0
        rows.append(dict(iteration=sample["iteration"], root_residual=maximum, worst_residual_field=field,
                         prepared=states["prepared"], mapped=states["mapped"]))
    for label, phase_label in (("prepared", "prepared"), ("mapped", "mapped")):
        prior = phase["tke"][phase_label]["current"]
        assert rows[-1][label]["negative"] == prior["negative"]
        assert rows[-1][label]["minimum_tke"] == prior["minimum"]
    persistent = int(np.count_nonzero(always_negative))
    assert persistent > 0
    start, end = rows[0], rows[-1]
    result = dict(
        status="verified_saved_preparation_tke_feasibility", records=rows, owned_wet_interfaces=int(wet.sum()),
        wet_interfaces_negative_at_every_sample=persistent, phase_inputs_bitwise_equal=True,
        root_residual_reduction_factor=start["root_residual"] / end["root_residual"],
        distance_to_nonnegative_final_over_initial=(
            end["prepared"]["scaled_distance_to_nonnegative"] / start["prepared"]["scaled_distance_to_nonnegative"]
        ),
        original_root_threshold=phase["original_root_threshold"],
        original_physical_gate_passed=False, new_ocean_steps=0, new_ocean_products=0,
        seconds=time.monotonic()-started, sources=spec["inputs"],
        specification_sha256=sha256(ROOT / f"{PREFIX}-specification.json"), producer_sha256=sha256(Path(__file__)),
    )
    output = ROOT / f"{PREFIX}-decision.json"
    assert not output.exists()
    write(output, result)


if __name__ == "__main__":
    main()
