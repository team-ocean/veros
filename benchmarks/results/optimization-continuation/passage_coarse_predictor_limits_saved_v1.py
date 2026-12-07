"""Check the frozen transport score and unresolved shear bound independently."""

import json
import math
from pathlib import Path
import time

import numpy as np

from passage_transport_attribution_v1 import LD, ROOT, arrays, digest, load
from passage_transport_history_saved_v1 import metrics, verify_analysis


def read(name):
    return json.loads((ROOT / name).read_text())


def main(output):
    started = time.monotonic()
    coarse_prefix = "passage-coarse-prolongation-v1"
    lift_prefix = "passage-coarse-lift-attribution-v1"
    spec_name = f"{coarse_prefix}-specification.json"
    lift_spec_name = f"{lift_prefix}-specification.json"
    decision_name = f"{coarse_prefix}-decision.json"
    lifted_name = f"{lift_prefix}-decision.json"
    spec, lift_spec, prediction, lifted = map(read, (spec_name, lift_spec_name, decision_name, lifted_name))
    assert prediction["specification_sha256"] == digest(ROOT / spec_name)
    assert lifted["specification_sha256"] == digest(ROOT / lift_spec_name)
    assert lifted["producer_sha256"] == lift_spec["producer_sha256"] == digest(ROOT / "passage_coarse_lift_attribution_v1.py")
    assert lift_spec["predictor_decision"]["sha256"] == digest(ROOT / decision_name)
    guarded_names = [f"{coarse_prefix}-{kind}-guard.json" for kind in ("predictor", "scorer")] + [f"{lift_prefix}-guard.json"]
    guards = [read(name) for name in guarded_names]
    assert all(not g.get("returncode") and not g.get("stop_reason") for g in guards)
    scored = read(f"{coarse_prefix}/scoring-specification.json")
    assert prediction["scoring_specification_sha256"] == digest(ROOT / coarse_prefix / "scoring-specification.json")
    assert scored["scorer_sha256"] == digest(ROOT / "passage_coarse_prolongation_score_v1.py")
    assert spec["predictor_sha256"] == digest(ROOT / "passage_coarse_prolongation_v1.py")
    stored = load(spec["storage_comparison"])
    storage_spec = load(dict(path="passage-transport-storage-v1-specification.json", sha256=stored["specification_sha256"]))
    history = load(storage_spec["history"])
    target = np.asarray(history["fine_transport_sv"], dtype=LD)
    native = load(spec["native_case"])
    c, f = native["runs"]
    assert lifted["maximum_equal_face_residual_m_per_s"] == 0
    name = f"{lift_prefix}-fields.npz"
    with arrays(dict(path=name, sha256=lifted["payload_sha256"])) as fields:
        area = fields["area"]
        truth, lift, mirror, quadratic, coarse = (fields[label] for label in ("fine", "lifted", "mirrored", "quadratic_mode", "coarse_prediction"))
        np.testing.assert_allclose((truth + mirror) / 2 - lift, quadratic, rtol=2e-10, atol=2e-13)
    stages = {}
    for label, selection in (("full_history", slice(None)), ("endpoint", -1)):
        weights = np.sqrt(area)
        a, b, m, q, p = (np.ravel(array[selection] * weights) for array in (truth, lift, mirror, quadratic, coarse))
        norm = math.hypot(*a)
        bound = 0.5 * math.hypot(*(a - m)) / norm
        error = a - p
        sq = math.fsum(error**2)
        error_from_missing = math.fsum((a - b) * error) / sq
        error_from_coarse = math.fsum((b - p) * error) / sq
        metrics_checked = dict(unresolved_error_projection=error_from_missing, coarse_state_error_projection=error_from_coarse,
                               unresolved_relative_to_fine=math.hypot(*(a - b)) / norm, coarse_state_relative_to_fine=math.hypot(*(b - p)) / norm,
                               quadratic_mode_relative_to_fine=math.hypot(*q) / norm, same_coarse_state_worst_case_lower_bound_relative_to_fine=bound)
        assert math.isclose(error_from_missing + error_from_coarse, 1, rel_tol=1e-12)
        for key, value in metrics_checked.items():
            assert math.isclose(value, lifted[label][key], abs_tol=2e-12, rel_tol=2e-10), key
        relative_prediction_error = math.hypot(*error) / norm
        assert math.isclose(relative_prediction_error, prediction["shear_errors"]["same_field"][label]["relative_error"], rel_tol=2e-10)
        stages[label] = metrics_checked

    face = 6 * c["horizontal_refinement"] + 1
    shares = area / area.sum()
    n = spec["steps"]
    transport = []
    with arrays(c["work_velocity_archive"]) as archive:
        for i in range(n):
            velocity = archive[f"u-{i:03d}"][face, 2:-2].astype(LD)
            net = c["samples"][i]["flow_sv"][4] - f["samples"][i]["flow_sv"][4]
            transport.append(metrics((velocity + coarse[i]) * area / 1e6 + net * shares))
    transport = np.asarray(transport)
    np.testing.assert_allclose(transport, prediction["predicted_transport_sv"], rtol=2e-10, atol=2e-12)
    summary = prediction["predicted_transport_summary"]
    defined, passed = verify_analysis(transport, target, summary, spec["comparison_fraction"], spec["block_steps"])
    endpoint = abs(transport[-1] - target[-1]) / target[-1]
    np.testing.assert_allclose(endpoint, summary["endpoint_relative_errors"], rtol=2e-10, atol=2e-12)
    assert not summary["endpoint_and_all_hours_pass"] and max(endpoint) > spec["comparison_fraction"]
    cost = sum(g["resource_budget"]["seconds"] for g in guards)
    result = dict(status="independently_verified_coarse_predictor_limits", clocks_verified=n, defined_steps=len(defined),
                  simultaneous_passing_steps=len(passed), original_coupled_gate_changed=False,
                  archived_pair_bound=stages, guarded_seconds=cost, seconds=time.monotonic() - started,
                  new_ocean_steps=0, new_ocean_products=0,
                  sources={name: digest(ROOT / name) for name in (spec_name, lift_spec_name, decision_name, lifted_name, *guarded_names)},
                  verifier_sha256=digest(Path(__file__)))
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main(ROOT / "passage-coarse-predictor-limits-v1-verification.json")
