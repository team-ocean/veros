"""Verify the completed published reverse replay and retain its exact cache entry."""

import hashlib
import json
from pathlib import Path
import shutil
import struct


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "published-reverse-cache-v2-decision.json"


def read(name):
    return json.loads((ROOT / name).read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    assert not OUTPUT.exists()
    spec = read("published-reverse-cache-v1-specification.json")
    archive = read(spec["input_specification"])
    building = read("published-reverse-cache-v2-seed-guard.json")
    loading = read("published-reverse-cache-v2-warm-guard.json")
    preflight = read("published-reverse-cache-v1-seed-guard.json")
    compiled = read("published-reverse-cache-v2-seed/result.json")
    manifest = read("published-reverse-cache-v2-seed/reverse-cache.json")
    warm_path = "published-reverse-cache-v2-warm/result.json"
    warm = read(warm_path)
    initial = read(spec["ordinary_reference"])
    legacy = read(archive["reference"])
    commit = archive["published_research_head"]
    assert building["public_head"] == loading["public_head"] == warm["provenance"]["commit"] == commit
    assert not building.get("status") and not loading.get("status")
    assert preflight["status"] == "error" and preflight["returncode"] == 1
    assert compiled["reverse_compilations"] == 1 and compiled["reverse_executions"] == 0
    assert compiled["stablehlo_sha256"] == read(spec["compile_only"])["stablehlo_sha256"]
    assert warm["gpu_extension"]["sha256"] == archive["gpu_extension_sha256"]
    assert warm["phase"] == "complete" and warm["status"] == "passed"
    assert warm["reverse_compiler_options"] is None and warm["reverse_cold_compiles"] == 0
    assert warm["differentiated_floating_carry_fields"] == 124
    assert warm["ordinary_variable_hashes"] == initial["ordinary_variable_hashes"] == warm["ordinary_replay_variable_hashes"]
    assert len(warm["ordinary_replay_variable_hashes"]) == 137
    assert warm["checkpoint_statistics"]["reverse_steps"] == 1
    (hit,) = warm["reverse_cache_hits"]
    assert hit["key"] == manifest["cache_key"] and warm["reverse_cache_entry_sha256"] == manifest["sha256"]
    assert (warm["rtol"], warm["atol"]) == (1e-5, 1e-9)
    for measured, prior, old in zip(warm["samples"], initial["independent_samples"], legacy["positive_samples"], strict=True):
        assert {key: measured[key] for key in prior} == prior
        assert [(measured[key], old[key]) for key in ("field", "index")] == [
            (prior["field"], prior["field"]), (prior["index"], prior["index"])
        ]
        a, b = measured["native_adjoint"], measured["independent_dense_transpose"]
        assert abs(a - b) <= 1e-9 + 1e-5 * abs(b) and measured["passed"]
        assert struct.pack("d", a) == struct.pack("d", old["native_adjoint"])

    entry = Path(loading["cache_directory"]) / (manifest["cache_key"] + "-cache")
    assert entry.stat().st_size == manifest["bytes"] and sha256(entry) == manifest["sha256"]
    destination = ROOT.parents[2] / "build" / "optimization-published-reverse-cache-v2"
    destination.mkdir(mode=0o700)
    saved = destination / entry.name
    with entry.open("rb") as reader, saved.open("xb") as writer:
        shutil.copyfileobj(reader, writer)
    saved.chmod(0o600)
    assert sha256(saved) == manifest["sha256"]
    seed_seconds = building["resource_budget"]["seconds"]
    warm_seconds = loading["resource_budget"]["seconds"]
    preflight_seconds = preflight["resource_budget"]["seconds"]
    decision = dict(
        status="verified_one_step_samples",
        commit=commit,
        seed=dict(seconds=seed_seconds, result="published-reverse-cache-v2-seed/result.json", **manifest),
        warm=dict(seconds=warm_seconds, result=warm_path, sha256=sha256(ROOT / warm_path), cache_load=hit),
        initial_preflight=dict(seconds=preflight_seconds, cause="missing filelock for the configured LRU byte cap"),
        total_guarded_seconds=seed_seconds + warm_seconds + preflight_seconds,
        samples=warm["samples"],
        replay_fields=137,
        legacy_optimization_disabled_samples_bitwise_equal=True,
        retained_cache_entry=str(saved),
        scope="Default CUDA compilation on the published typed-CUDA stack, with the verified cache entry. The exact selected one-step samples and replay pass. The legacy default failure is preserved. Repeated workflow speed, wider derivative coverage and a unique explanation of the legacy discrepancy remain open.",
    )
    OUTPUT.write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps({key: decision[key] for key in ("status", "total_guarded_seconds", "replay_fields", "retained_cache_entry")}))


if __name__ == "__main__":
    main()
