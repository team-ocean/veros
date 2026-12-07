"""Verify the cached reverse samples with independent dense forward columns."""

import json
from pathlib import Path
import time

import numpy as np

from published_reverse_tracer_seeds_v2 import PREFIX, ROOT, evidence, read, sha256


def dense_forward(data, column, dt, epsilon):
    wet = data["maskT"][column]
    thickness = (data["hfacT"][column] * data["dzt"])[wet]
    cells = len(thickness)
    bottom = int(data["kbot"][column]) - 1
    stages = []
    for key in ("K_33", "kappaH"):
        matrix = np.eye(cells)
        for i in range(cells - 1):
            interface = bottom + i
            diffusion = dt * data[key][column, interface] / data["dzw"][interface]
            matrix[i, i] += diffusion / thickness[i]
            matrix[i + 1, i + 1] += diffusion / thickness[i + 1]
            matrix[i, i + 1] -= diffusion / thickness[i]
            matrix[i + 1, i] -= diffusion / thickness[i + 1]
        stages.append(matrix)
    injection = -(0.5 + epsilon) * dt * np.eye(cells)
    return np.linalg.solve(stages[1], np.linalg.solve(stages[0], injection))


def main(output):
    started = time.monotonic()
    names = (f"{PREFIX}-specification.json", f"{PREFIX}/result.json", f"{PREFIX}-guard.json")
    spec, raw, guard = [read(name) for name in names]
    prior, warm, manifest, original = evidence(spec)
    assert raw["status"] == "completed_tracer_seed_comparison" and not guard.get("returncode") and not guard.get("stop_reason")
    assert raw["specification_sha256"] == sha256(ROOT / names[0])
    assert raw["producer_sha256"] == spec["producer_sha256"] == sha256(ROOT / "published_reverse_tracer_seeds_v2.py")
    for name, expected_digest in spec["prior_attempt"].items():
        assert sha256(ROOT / name) == expected_digest
    first_guard = read("published-reverse-tracer-seeds-v1-guard.json")
    assert first_guard["status"] == "error" and first_guard["returncode"] == 1
    assert raw["cache_entry_sha256"] == guard["retained_entry_sha256"] == manifest["sha256"]
    assert guard["public_head"] == prior["commit"] and guard["gpu_extension_sha256"] == original["gpu_extension_sha256"]
    assert raw["runtime"] == original["runtime"] and raw["denied_cold_reverse_compiles"] == 0
    assert raw["ordinary_variable_hashes"] == warm["ordinary_variable_hashes"] and len(raw["ordinary_variable_hashes"]) == 137
    assert len(raw["cache_hits"]) == 1 and raw["cache_hits"][0]["key"] == manifest["cache_key"]
    assert raw["new_reverse_calls"] == 3 and raw["new_forward_steps"] <= spec["budget"]["maximum_forward_steps"]
    budget = guard["resource_budget"]
    assert budget["seconds"] <= spec["budget"]["timeout_seconds"]
    assert budget["sampled_peak_process_tree_mib"] <= spec["budget"]["process_memory_mib"]
    payload = ROOT / PREFIX / "dense-inputs.npz"
    assert sha256(payload) == raw["dense_payload_sha256"]
    first_payload = ROOT / "published-reverse-tracer-seeds-v1/dense-inputs.npz"
    with np.load(payload, allow_pickle=False) as data, np.load(first_payload, allow_pickle=False) as first:
        assert data.files == first.files
        for field in data.files:
            np.testing.assert_array_equal(data[field], first[field])
        local_seeds = data["seeds"]
        columns = data["controls"].tolist()
        wet = data["maskT"]
        np.testing.assert_array_equal(columns, spec["columns"])
        assert wet.sum(axis=1).tolist() == raw["verified_wet_levels"]
        np.testing.assert_array_equal(local_seeds[0], local_seeds[1] + local_seeds[2])
        assert not local_seeds[1, :, 1].any() and not local_seeds[2, :, 0].any()
        expected = np.zeros_like(local_seeds)
        for column, support in enumerate(wet):
            forward = dense_forward(data, column, spec["dt_tracer"], spec["adams_bashforth_epsilon"])
            expected[:, column][..., support] = local_seeds[:, column][..., support] @ forward
        np.testing.assert_allclose(expected, data["dense"], rtol=2e-12, atol=2e-10)
    mask = np.broadcast_to(wet[:, None, :], expected.shape[1:])
    rtol, atol = spec["rtol"], spec["atol"]
    assert (rtol, atol) == (warm["rtol"], warm["atol"])
    observed = {}
    decisions = {}
    for index, name in enumerate(("mixed", "temperature", "salinity")):
        row = raw["lanes"][name]
        native = observed[name] = np.asarray(row["native"])
        assert native.shape == mask.shape and np.isfinite(native).all()
        assert row["replay_fields"] == 137
        assert row["wet_comparisons"] == int(mask.sum())
        residual = abs(native[mask] - expected[index][mask])
        ratios = residual / (atol + rtol * abs(expected[index][mask]))
        assert bool(max(ratios) <= 1) == row["passed"]
        decisions[name] = dict(passing=int(np.count_nonzero(ratios <= 1)), tested=len(ratios),
                               maximum_absolute_error=float(max(residual)), maximum_error_over_budget=float(max(ratios)),
                               reverse_wrapper_cache_size=row["reverse_wrapper_cache_size"])
    original_samples = {}
    for old in warm["samples"]:
        x, y, z, _ = old["index"]
        tracer = ("dtemp", "dsalt").index(old["field"])
        value = float(observed["mixed"][columns.index([x, y]), tracer, z])
        original_samples[old["field"]] = dict(value=value, previous=old["native_adjoint"], bitwise_equal=value.hex() == old["native_adjoint"].hex())
    cross = {"temperature_seed": float(np.max(abs(observed["temperature"][:, 1][wet]))),
             "salinity_seed": float(np.max(abs(observed["salinity"][:, 0][wet])))}
    additivity = np.max(abs((observed["mixed"] - observed["temperature"] - observed["salinity"])[mask]))
    result = dict(
        status="independently_verified_cached_tracer_seed_comparison",
        all_comparisons_pass=all(v["passing"] == v["tested"] for v in decisions.values()),
        lanes=decisions, original_samples=original_samples, cross_tracer_max_absolute=cross,
        mixed_minus_separate_max_absolute=float(additivity),
        ordinary_fields_and_replay=137, reverse_cache_hits=raw["cache_hits"], cold_reverse_compiles=0,
        forward_steps=raw["new_forward_steps"], reverse_calls=raw["new_reverse_calls"],
        guarded_seconds=budget["seconds"], sampled_peak_process_tree_mib=budget["sampled_peak_process_tree_mib"],
        retained_first_attempt_seconds=first_guard["resource_budget"]["seconds"],
        cumulative_tracer_seed_guarded_seconds=first_guard["resource_budget"]["seconds"] + budget["seconds"],
        linked_cache_guarded_seconds=prior["total_guarded_seconds"],
        cumulative_guarded_seconds=prior["total_guarded_seconds"] + first_guard["resource_budget"]["seconds"] + budget["seconds"],
        scope="One pinned build and zero-control day. Both original column locations and all wet levels in the old temperature and salinity history slices. Verification uses dense forward basis maps and three different terminal cotangents. This is separate from the complete-objective and longer-horizon gates.",
        sources={name: sha256(ROOT / name) for name in (*names, spec["cache_decision"], spec["manifest"], f"{PREFIX}/dense-inputs.npz")},
        seconds=time.monotonic() - started, verifier_sha256=sha256(Path(__file__)),
    )
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
