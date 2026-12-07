"""Verify the cached pressure response from saved native fields and wet flux balances."""

import json
from pathlib import Path
import time

import numpy as np

from published_anchor_pressure_oracle_v1 import PREFIX, anchored
from published_directional_ordinary_v1 import read
from published_geometry_anchor_v1 import PAYLOAD, ROOT, sha256


def flux_residual(pressure, fields, spec, ray):
    x, y = ray["face"]
    h = fields["hu"][2:-2, 2:-2]
    v = fields["hv"][2:-2, 2:-2]
    zonal = h * fields["dyt"][None, 2:-2] / (fields["dxu"][2:-2, None] * fields["cost"][None, 2:-2])
    meridional = v * fields["dxt"][2:-2, None] * fields["cosu"][None, 2:-2] / fields["dyu"][None, 2:-2]
    q_u = zonal * (pressure - np.roll(pressure, -1, axis=0))
    q_v = meridional[:, :-1] * (pressure[:, :-1] - pressure[:, 1:])
    net = q_u - np.roll(q_u, 1, axis=0)
    net[:, :-1] += q_v
    net[:, 1:] -= q_v
    area = fields["dxt"][2:-2, None] * fields["dyt"][None, 2:-2] * fields["cost"][None, 2:-2]
    net += pressure * area / (spec["gravity"] * spec["dt_mom"] * spec["dt_tracer"])
    if ray["field"] == "du":
        hfac = fields["hfacU"][x, y]
        face_length = fields["dyt"][y]
        neighbor = (x - 1, y - 2)
    else:
        hfac = fields["hfacV"][x, y]
        face_length = fields["dxt"][x] * fields["cosu"][y]
        neighbor = (x - 2, y - 1)
    thickness = hfac * fields["dzt"]
    injected = face_length * thickness.sum() * ray["amplitude"] * (0.5 + spec["adams_bashforth_epsilon"])
    rhs = np.zeros_like(pressure)
    rhs[x - 2, y - 2], rhs[neighbor] = injected, -injected
    weight = fields["maskT"][2:-2, 2:-2, -1]
    relative = np.linalg.norm((net - rhs)[weight]) / np.linalg.norm(rhs)
    return float(relative), thickness


def main(output):
    started = time.monotonic()
    spec_name = f"{PREFIX}-specification.json"
    native_name = f"{PREFIX}/native.json"
    oracle_name = f"{PREFIX}/oracle.json"
    guard_name = f"{PREFIX}-native-guard.json"
    oracle_guard_name = f"{PREFIX}-oracle-guard.json"
    lineage = f"{PREFIX}/native-specification.json"
    spec, raw, oracle, guard, oracle_guard, frozen = map(read, (spec_name, native_name, oracle_name, guard_name, oracle_guard_name, lineage))
    assert raw["status"] == "completed_cached_surface_pressure_comparison" and not guard.get("returncode") and not guard.get("stop_reason")
    assert raw["producer_sha256"] == frozen["producer_sha256"] == sha256(ROOT / "published_anchor_pressure_native_v1.py")
    assert all(sha256(ROOT / name) == digest for name, digest in frozen["sources"].items())
    assert len(raw["cache_hits"]) == 1 and not raw["denied_cold_reverse_compiles"]
    previous = read(spec["tracer_reference"], spec["tracer_reference_sha256"])
    assert raw["cache_hits"][0]["key"] == previous["reverse_cache_hits"][0]["key"]
    assert raw["anchor_matches"] == raw["replay_fields"] == 137 and len(raw["ordinary_field_hashes"]) == 137
    assert raw["new_forward_steps"] <= spec["budget"]["maximum_forward_steps"] and raw["new_reverse_calls"] == 1
    capture, (_, source, _, _) = anchored(spec)
    assert guard["public_head"] == source["published_research_head"] and raw["runtime"] == source["runtime"]
    assert guard["gpu_extension_sha256"] == source["gpu_extension_sha256"] and raw["retained_cache_sha256"] == guard["retained_entry_sha256"]
    indices = {name: index for index, name in enumerate(capture["variable_names"])}
    with np.load(PAYLOAD, allow_pickle=False) as data:
        fields = {name: data[f"leaf_{indices[name]}"] for name in ("maskT", "hu", "hv", "hfacU", "hfacV", "dxu", "dyu", "dxt", "dyt", "cost", "cosu", "dzt")}
    oracle_payload = ROOT / PREFIX / "oracle.npz"
    native_payload = ROOT / PREFIX / "native-pressures.npz"
    assert sha256(oracle_payload) == oracle["payload_sha256"] and sha256(native_payload) == raw["pressure_payload_sha256"]
    rows = {}
    with np.load(oracle_payload, allow_pickle=False) as model, np.load(native_payload, allow_pickle=False) as native:
        surface = model["wet_surface"]
        np.testing.assert_array_equal(surface, fields["maskT"][2:-2, 2:-2, -1])
        assert surface.sum() == oracle["wet_pressure_rows"]

        def observable(data):
            return sum(np.longdouble(weight) * data[x - 2, y - 2] for x, y, weight in spec["pressure_weights"])

        for ray in spec["rays"]:
            label, amplitude = ray["field"], ray["amplitude"]
            exact = model[f"{label}_pressure"]
            residual, thickness = flux_residual(exact, fields, spec, ray)
            assert residual < spec["oracle_relative_residual_limit"]
            target = float(observable(exact.astype(np.longdouble)))
            assert np.isclose(target, oracle["rows"][label]["contraction"], rtol=2e-12, atol=1e-13)
            predicted_profile = (target / amplitude) * (thickness / thickness.sum())
            np.testing.assert_allclose(predicted_profile, model[f"{label}_gradient"], rtol=2e-12, atol=2e-10)
            gradient = np.asarray(raw["differences"][f"{label}_adjoint"])
            wet = thickness > 0
            native_contraction = float(amplitude * gradient[wet].sum(dtype=np.longdouble))
            relative_profile_budget = abs(gradient[wet] - predicted_profile[wet]) / (spec["atol"] + spec["rtol"] * abs(predicted_profile[wet]))
            tolerance = spec["atol"] + spec["rtol"] * abs(target)
            checks = []
            for i, row in enumerate(raw["differences"][label]):
                assert row["epsilon"] == spec["scales"][i]
                plus, minus = [native[f"{label}_{i}_{side}"].astype(np.longdouble) for side in ("plus", "minus")]
                np.testing.assert_allclose([observable(plus), observable(minus)], row["observations"], rtol=2e-12, atol=2e-12)
                fd = (plus - minus) / (2 * row["epsilon"])
                centered = float(observable(fd))
                assert np.isclose(centered, row["centered"], rtol=2e-10, atol=2e-10)
                relative_spatial_error = np.linalg.norm((fd - exact)[surface]) / np.linalg.norm(exact[surface])
                checks.append(dict(epsilon=row["epsilon"], contraction=centered, error_over_tolerance=abs(centered-target) / tolerance,
                                   full_wet_pressure_relative_l2=float(relative_spatial_error)))
            agreement = abs(checks[0]["contraction"] - checks[1]["contraction"]) / tolerance
            rows[label] = dict(oracle=target, adjoint=native_contraction, wet_levels=int(wet.sum()),
                               independent_wet_pressure_residual=residual, max_profile_error_over_tolerance=float(max(relative_profile_budget)),
                               adjoint_error_over_tolerance=abs(native_contraction - target) / tolerance,
                               adjacent_difference_over_tolerance=agreement, centered=checks,
                               passes=bool(max(relative_profile_budget) <= 1 and abs(native_contraction - target) <= tolerance
                                           and all(row["error_over_tolerance"] <= 1 for row in checks) and agreement <= 0.25))
    budget = guard["resource_budget"]
    sources = (spec_name, native_name, oracle_name, guard_name, oracle_guard_name, lineage, f"{PREFIX}/oracle.npz", f"{PREFIX}/native-pressures.npz")
    result = dict(status="independently_verified_anchor_pressure_comparison", all_comparisons_pass=all(row["passes"] for row in rows.values()),
                  rows=rows, anchor_matches=raw["anchor_matches"], replay_fields=raw["replay_fields"], cache_hits=raw["cache_hits"],
                  native_forward_steps=raw["new_forward_steps"], reverse_calls=raw["new_reverse_calls"],
                  guarded_seconds=budget["seconds"] + oracle_guard["resource_budget"]["seconds"],
                  native_guarded_seconds=budget["seconds"], sampled_peak_process_tree_mib=budget["sampled_peak_process_tree_mib"],
                  linked_cache_and_pressure_seconds=previous["cumulative_guarded_seconds"] + budget["seconds"] + oracle_guard["resource_budget"]["seconds"],
                  sources={name: sha256(ROOT / name) for name in sources}, seconds=time.monotonic() - started,
                  verifier_sha256=sha256(Path(__file__)), scope=spec["decision"])
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
