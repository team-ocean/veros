"""Seed and reuse the published CUDA reverse through JAX's persistent cache."""

import hashlib
import json
import os
from pathlib import Path
import sys
import time


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seed(output, expected_ir, cache):
    from published_reverse_compile_v1 import main

    main(output, expected_ir)
    (entry,) = cache.glob("jit_reverse-*-cache")
    manifest = dict(cache_key=entry.name[:-6], sha256=digest(entry), bytes=entry.stat().st_size)
    output.with_name("reverse-cache.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Saved reverse executable", json.dumps(manifest), flush=True)


def warm(output, cache, manifest, reference):
    from jax._src import compiler
    from published_reverse_v2 import run

    entry = cache / (manifest["cache_key"] + "-cache")
    assert entry.stat().st_size == manifest["bytes"] and digest(entry) == manifest["sha256"]
    read_cache = compiler._cache_read
    compile_and_load = compiler.backend_compile_and_load
    hits = []

    def read_reverse_cache(module_name, key, *args):
        if module_name != "jit_reverse":
            return read_cache(module_name, key, *args)
        assert key == manifest["cache_key"], "Reverse cache key differs from the cold worker"
        checkpoint = json.loads(output.read_text())
        assert checkpoint["ordinary_variable_hashes"] == reference["ordinary_variable_hashes"]
        assert checkpoint["independent_samples"] == reference["independent_samples"]
        started = time.monotonic()
        executable, prior_compile_time = read_cache(module_name, key, *args)
        assert executable is not None, "Reverse executable missing from the cache"
        hits.append(dict(key=key, load_seconds=time.monotonic() - started, cached_compile_seconds=prior_compile_time))
        print("Loaded the verified reverse cache entry", json.dumps(hits[-1]), flush=True)
        return executable, prior_compile_time

    def no_cold_reverse(backend, computation, *args, **kwargs):
        assert str(computation.operation.attributes["sym_name"]) != '"jit_reverse"', "Cold reverse compilation denied"
        return compile_and_load(backend, computation, *args, **kwargs)

    compiler._cache_read = read_reverse_cache
    compiler.backend_compile_and_load = no_cold_reverse
    report = run(output)
    assert report["phase"] == "complete" and len(hits) == 1
    report.update(reverse_cache_hits=hits, reverse_cold_compiles=0, reverse_cache_entry_sha256=manifest["sha256"])
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(status=report["status"], samples=report["samples"], cache=hits)), flush=True)


if __name__ == "__main__":
    lane, output, expected_ir, manifest, reference = sys.argv[1:]
    cache = Path(os.environ["JAX_COMPILATION_CACHE_DIR"])
    assert cache.is_dir() and cache.stat().st_uid == os.getuid() and cache.stat().st_mode & 0o077 == 0
    if lane == "seed":
        seed(Path(output), expected_ir, cache)
    else:
        assert lane == "warm"
        warm(Path(output), cache, json.loads(Path(manifest).read_text()), json.loads(Path(reference).read_text()))
