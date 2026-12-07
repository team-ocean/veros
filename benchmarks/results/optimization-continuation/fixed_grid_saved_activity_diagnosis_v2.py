"""Inspect saved grid-response branch margins without model or AD calls."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "fixed-grid-saved-activity-diagnosis-v2-specification.json"
OUTPUT = ROOT / "fixed-grid-saved-activity-diagnosis-v2.json"


def reference(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert reference(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def group_norm(value):
    return np.linalg.norm(value, axis=2).tolist()


def profile_remainders(parent, conditional):
    baseline = np.asarray(next(row for row in parent["evaluations"]
                               if row.get("label") == "admission-ordinary")["profiles"])
    tangent = np.asarray(parent["derivative_audits"][0]["profile_tangent"])
    scale = np.asarray([0.05, 0.02])[:, None, None]
    rows = []
    for family, values in (("original", parent["evaluations"]), ("frozen_convection", conditional["trajectories"])):
        for epsilon in (0.003, 0.001):
            plus = min(values, key=lambda row: abs(row["coordinate"] - (0.05 + epsilon)))
            minus = min(values, key=lambda row: abs(row["coordinate"] - (0.05 - epsilon)))
            assert abs(plus["coordinate"] - (0.05 + epsilon)) < 1e-14
            assert abs(minus["coordinate"] - (0.05 - epsilon)) < 1e-14
            plus, minus = np.asarray(plus["profiles"]), np.asarray(minus["profiles"])
            even = ((plus + minus) / 2 - baseline) / scale
            odd = ((plus - minus) / 2 - epsilon * tangent) / scale
            rows.append(dict(family=family, epsilon=epsilon, even_norm=group_norm(even),
                             odd_norm=group_norm(odd), derivative_discrepancy_norm=group_norm(odd / epsilon),
                             plus_remainder=group_norm(even + odd), minus_remainder=group_norm(even - odd),
                             odd_by_depth=odd.tolist()))
    return rows


def samples(mask, arrays, latitude, maximum):
    selected = np.flatnonzero(mask.ravel())[:maximum]
    result = []
    for flat in selected:
        step, x, y, z = np.unravel_index(flat, mask.shape)
        result.append(dict(step_number=int(step + 1), halo_inclusive_index=[int(x), int(y), int(z)],
                           latitude_degrees=float(latitude[y]),
                           Nsqr={label: float(value[step, x, y, z]) for label, value in arrays.items()}))
    return result


def run():
    assert not OUTPUT.exists(), "Preserve earlier evidence"
    started = time.perf_counter()
    spec = json.loads(SPEC.read_text())
    activity = json.loads(checked(spec["activity"]).read_text())
    parent = json.loads(checked(spec["parent"]).read_text())
    conditional = json.loads(checked(spec["conditional"]).read_text())
    for item in spec["verifications"]:
        assert json.loads(checked(item).read_text())["status"] == "passed"
    assert activity["status"] == conditional["status"] == "measured"
    assert parent["status"] == "failed"
    source_maps_equal = all(report["provenance"]["source_sha256"] == parent["provenance"]["source_sha256"]
                            for report in (activity, conditional))
    parent_sources = parent["provenance"]["source_sha256"]
    allowed_extensions = {"benchmarks/ad_demos/passage_pressure.py", "benchmarks/ad_demos/passage_response.py",
                          "benchmarks/ad_demos/energy_limited_column.py"}
    manifest_extensions = []
    for label, report in (("activity", activity), ("conditional", conditional)):
        sources = report["provenance"]["source_sha256"]
        assert set(parent_sources) <= set(sources)
        assert all(sources[name] == digest for name, digest in parent_sources.items())
        extra = set(sources) - set(parent_sources)
        assert extra <= allowed_extensions
        manifest_extensions.append(dict(label=label, extra_sources=sorted(extra),
                                        original_source_count=len(parent_sources),
                                        common_sources_identical=True))
    current_changes = [name for name, digest in parent["provenance"]["source_sha256"].items()
                       if reference(name)["sha256"] != digest]
    arrays = {}
    saved_refs = []
    wet = None
    for row in activity["trajectories"]:
        path = checked(row["arrays"])
        saved_refs.append(reference(path))
        with np.load(path) as archive:
            arrays[row["label"]] = archive["Nsqr"]
            candidate_wet = archive["wet_maskW"]
            if wet is None:
                wet = candidate_wet.astype(bool)
            else:
                assert np.array_equal(wet, candidate_wet)
    assert set(arrays) == {"baseline", "plus", "minus"}
    assert all(value.shape == (30, 94, 44, 15) for value in arrays.values())
    # Exclude halos, dry locations and the copied top Nsqr entry. These are
    # input-slot values, not neutral quadrature gradients.
    owned = np.zeros_like(wet)
    owned[2:-2, 2:-2, :-1] = wet[2:-2, 2:-2, :-1]
    eligible = np.broadcast_to(owned, arrays["baseline"].shape)
    endpoint = next(row for row in parent["evaluations"] if row.get("label") == "admission-ordinary")
    saved_refs.append(endpoint["state"])
    with np.load(checked(endpoint["state"])) as archive:
        latitude = archive["yt"]
    baseline = arrays["baseline"]
    counts = []
    for label, value in arrays.items():
        selected = value[eligible]
        assert np.isfinite(selected).all()
        counts.append(dict(label=label, owned_wet_internal_interface_steps=int(selected.size),
                           exactly_zero=int(np.count_nonzero(selected == 0)),
                           negative=int(np.count_nonzero(selected < 0)),
                           minimum_absolute_Nsqr=float(np.min(np.abs(selected))),
                           near_zero=[dict(threshold=threshold, count=int(np.count_nonzero(abs(selected) <= threshold)))
                                      for threshold in spec["near_zero_thresholds_s2"]]))
    baseline_zero = eligible & (baseline == 0)
    crossings = []
    for label in ("plus", "minus"):
        changed = eligible & ((arrays[label] < 0) != (baseline < 0))
        crossings.append(dict(label=label, changed_interface_steps=int(np.count_nonzero(changed)),
                              baseline_exactly_zero_at_change=int(np.count_nonzero(changed & baseline_zero)),
                              per_step=np.count_nonzero(changed, axis=(1, 2, 3)).tolist(),
                              examples=samples(changed, arrays, latitude, spec["maximum_examples"])))
    secant = (arrays["plus"] - arrays["minus"]) / (2 * spec["coordinate_epsilon"])
    zero_direction_split = baseline_zero & ((arrays["plus"] < 0) != (arrays["minus"] < 0))
    result = dict(status="measured", producer=reference(__file__), specification=reference(SPEC),
                  parents=[spec["activity"], spec["parent"], spec["conditional"]], saved_arrays=saved_refs,
                  source_maps_equal=source_maps_equal, original_common_sources_identical=True, manifest_extensions=manifest_extensions, current_source_differences=current_changes,
                  input_Nsqr_counts=counts, input_convective_crossings=crossings,
                  baseline_zero_with_opposite_pair_activity=int(np.count_nonzero(zero_direction_split)),
                  baseline_zero_examples=samples(baseline_zero, arrays, latitude, spec["maximum_examples"]),
                  baseline_zero_secant_maximum=float(np.max(np.where(baseline_zero, abs(secant), 0))),
                  profile_remainders=profile_remainders(parent, conditional),
                  new_model_steps=0, new_AD_calls=0, numerical_admission_promoted=False,
                  scope=spec["scope"], seconds=time.perf_counter() - started)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status=result["status"], result=str(OUTPUT), seconds=result["seconds"])))


if __name__ == "__main__":
    run()
