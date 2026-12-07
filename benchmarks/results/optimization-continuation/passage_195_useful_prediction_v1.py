"""Evaluate the predeclared paired-exchange forecasts against saved ordinary runs."""

import json
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-195-useful-prediction-v1"


def main():
    began = time.monotonic()
    spec_ref = ref(ROOT / (PREFIX + "-specification.json"))
    spec = json.loads(checked(spec_ref).read_text())
    tangent_ref = ref(ROOT / "passage-anisotropic-tangent-195-cpu-v1-decision.json")
    tangent = json.loads(checked(tangent_ref).read_text())
    tangent_report = json.loads(checked(tangent["report"]).read_text())
    tangent_spec = json.loads(checked(tangent_report["specification"]).read_text())
    assert tangent_spec["anchor_depth_m"] == spec["anchor_depth_m"]
    assert tangent["local_tangent_passes"]
    strong = json.loads(checked(spec["independent_finite"]).read_text())
    assert strong["section_passes"] and all(section["passes"] for section in strong["finite_changes"]["195"].values())
    native = json.loads(checked(spec["native_finite"]).read_text())
    assert native["finite_change_passes"]
    anchor = spec["anchor_depth_m"]
    target = spec["target_depth_m"]
    delta = target - anchor
    derivatives = np.asarray(tangent["tangent_sv_per_m"])
    base = np.asarray(tangent_report["tangent_value_sv"])
    rows = {}
    for i, cut in enumerate(map(str, tangent["sections_m"])):
        true_partial = -native["results"][str(anchor)][cut]["signed_changes"]["candidate_sv"]["paired"]
        true_independent = -strong["finite_changes"][str(anchor)][cut]["whole_sv"]["paired"]
        assert abs(true_partial + strong["finite_changes"][str(anchor)][cut]["partial_sv"]["paired"]) <= 1e-14
        direction = base[i, :2] + delta * derivatives[i, :2]
        single = float(delta * derivatives[i, 3])
        directional = float(np.min(direction) - base[i, 3])
        # Solve the equality of the two frozen linear directional forecasts.
        crossing = anchor - (base[i, 0] - base[i, 1]) / (derivatives[i, 0] - derivatives[i, 1])
        assert min(anchor, target) < crossing < max(anchor, target)
        outcomes = {}
        for name, predicted in (("local_paired_tangent", single), ("minimum_of_directional_tangents", directional)):
            outcomes[name] = {
                variant: dict(observed_change_sv=observed, predicted_change_sv=predicted,
                    absolute_error_sv=abs(predicted - observed),
                    relative_error=abs(predicted - observed) / abs(observed),
                    passes=abs(predicted - observed) <= spec["relative_change_tolerance"] * abs(observed) + spec["absolute_sv"])
                for variant, observed in (("native_partial", true_partial), ("independent_whole", true_independent))}
        rows[cut] = dict(predicted_directional_tie_depth_m=float(crossing), forecasts=outcomes)

    result = dict(status="verified_saved_useful_change_forecasts", results=rows,
        prediction_depths_m=[anchor, target], tangent=tangent_ref, producer=ref(__file__), specification=spec_ref,
        ordinary_steps=0, AD_calls=0, optimization_calls=0, original_coupled_gate_passes=False,
        local_tangent_passes=tangent["local_tangent_passes"], host_seconds=time.monotonic() - began)
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
