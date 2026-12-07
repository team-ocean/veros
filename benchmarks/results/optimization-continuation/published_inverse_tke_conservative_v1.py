"""Verify the frozen recipient switch with the advective work conserved."""

from decimal import Decimal as D, localcontext
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from published_directional_ordinary_v1 import read
from published_directional_v1 import ROOT, sha256
from published_inverse_tke_source_saved_v1 import reconstruct
from published_inverse_tke_source_v1 import fixed_evidence


PARENT = "published-inverse-tke-source-v1-decision.json"
PARENT_SHA256 = "8154663df325c34766e032379dedc1e91cec17784ca7027b8498442a33294655"
ALLOCATION_SOURCE_SHA256 = "78858955a270abfd636ca48c073621fb63fb99b45f143b5ac37530a528c109ac"


def main(output):
    parent = read(PARENT, PARENT_SHA256)
    assert parent["status"] == "verified_local_sign_gated_source"
    names = ("published-inverse-tke-source-v1-specification.json", "published-inverse-tke-source-v1/result.json",
             "published-inverse-tke-source-v1-guard.json")
    spec, raw, guard = [read(name, parent["sources"][name]) for name in names]
    source = subprocess.check_output(["git", "show", f"{guard['public_head']}:veros/core/tke_energy.py"], cwd=ROOT.parent.parent.parent)
    assert hashlib.sha256(source).hexdigest() == ALLOCATION_SOURCE_SHA256
    _, layer, archived, _, _, closure, _ = fixed_evidence(spec)
    frame = layer["source_frame"]
    assert sha256(Path(frame["path"])) == frame["sha256"]
    level = raw["level"]
    row = raw["paths"]["1e-05"]["captures"]["17"]
    col = raw["target"]
    with np.load(frame["path"], allow_pickle=False) as history:
        area = history["value_area_t"]
    digest = hashlib.sha256(np.ascontiguousarray(area)).hexdigest()
    assert all(item["boundaries"][0]["field_digests"]["area_t"] == digest for item in archived["paths"].values())
    cell_area = float(area[col["owned_x"] + 2, col["owned_y"] + 2])
    assert row["maskW"][level] and level < len(row["dzw"]) - 1
    with localcontext() as context:
        context.prec = 65
        volume = D.from_float(row["recipient_volume_m3"])
        removed = D.from_float(cell_area) * D.from_float(row["dzw"][level])
        before = D.from_float(row["redistributed_rate"])
        allocated = D.from_float(row["allocated_power_m5_s3"])
        assert 0 < removed < volume and before < 0
        assert abs(allocated - before * volume) <= abs(allocated) * D("1e-14")
        # The original total work is held fixed and the one recipient is removed.
        rate = before * volume / (volume - removed)
        assert abs(rate * (volume - removed) - before * volume) < D("1e-50")
        switched = dict(row, P_diss_adv=[
            float(rate) if value != 0 and k != level else 0 for k, value in enumerate(row["P_diss_adv"])
        ])
        start, result, *_ = reconstruct(switched, raw["settings"])
        at_zero = list(row["input_tke"])
        at_zero[level] = 0.0
        _, zero_receives, *_ = reconstruct(dict(row, input_tke=at_zero), raw["settings"])
        _, zero_excluded, *_ = reconstruct(dict(switched, input_tke=at_zero), raw["settings"])
        below_threshold = result[level - start]
        threshold = D.from_float(closure["day18_tke_threshold_at_fixed_other_inputs"])
        jump = zero_receives[level - start] - zero_excluded[level - start]
        assert 0 < below_threshold < threshold and jump > D("8e-6")

        # For the existing regularized weight E/(E + dt*abs(rate)), the local
        # specific energy transfer over dt is bounded by E for either sign of
        # rate. The available energy's occupied/nominal width factor cancels the
        # conversion to the occupied control volume. A frozen damped diffusion
        # solve cannot amplify that one-entry perturbation in maximum norm.
        local_bank = D.from_float(row["input_tke"][level])
        assert 0 < local_bank < jump and below_threshold + local_bank < threshold
        report = dict(
            status="verified_conservative_frozen_recipient_switch",
            local_tke_without_recipient_j_per_kg=float(below_threshold),
            fixed_state_jump_at_zero_j_per_kg=float(jump),
            fractional_change_in_remaining_rate=float(rate / before - 1),
            recipient_volume_fraction=float(removed / volume),
            fixed_stage_existing_bounded_local_transfer_cap_j_per_kg=float(local_bank),
            local_jump_to_bounded_transfer_cap=float(jump / local_bank),
            activation_threshold_j_per_kg=float(threshold),
            scope=("The conservative switch freezes all other recipient decisions, the global work, the "
                   "native column coefficients and the other source terms. The alternative-law bound applies "
                   "only to a single local allocation, without its changed global distribution or other update terms."),
            new_ocean_steps=0, new_ocean_products=0, producer_sha256=sha256(Path(__file__)),
            sources={name: sha256(ROOT / name) for name in (*names, PARENT)},
            allocation_source_sha256=ALLOCATION_SOURCE_SHA256,
        )
    with output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print({name: report[name] for name in (
        "status", "local_tke_without_recipient_j_per_kg", "fixed_state_jump_at_zero_j_per_kg",
        "fractional_change_in_remaining_rate", "local_jump_to_bounded_transfer_cap")})


if __name__ == "__main__":
    main(ROOT / "published-inverse-tke-conservative-v1-decision.json")
