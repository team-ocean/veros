"""Recheck the archived geometry direction on the published native timestep."""

import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parent
TOPOLOGY = ("maskT", "maskU", "maskV", "maskW", "maskZ", "kbot")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    from jax._src import compiler
    import numpy as np
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros.checkpointing import BinomialSchedule, CheckpointedIntegrator
    from veros.core.special import tdma_

    assert jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    spec = json.loads((ROOT / "published-directional-v1-specification.json").read_text())
    localization = json.loads((ROOT / spec["localization"]).read_text())
    frame = next(row["arrays"] for row in localization["tangents"] if row["boundary"] == 0)
    window = next(row["arrays"] for row in localization["windows"] if row["start"] == 0)
    for item in (frame, window):
        assert sha256(Path(item["path"])) == item["sha256"]
    cache_decision = json.loads((ROOT / spec["cache_decision"]).read_text())
    reference = json.loads((ROOT / cache_decision["warm"]["result"]).read_text())
    cache = Path(os.environ["JAX_COMPILATION_CACHE_DIR"])
    key = cache_decision["seed"]["cache_key"]
    assert sha256(cache / (key + "-cache")) == cache_decision["seed"]["sha256"]
    hits = []
    read_cache = compiler._cache_read
    compile_and_load = compiler.backend_compile_and_load

    def checked_cache(module, actual_key, *args):
        if module != "jit_reverse":
            return read_cache(module, actual_key, *args)
        assert actual_key == key, "Reverse cache key changed"
        started = time.monotonic()
        executable, cold_seconds = read_cache(module, actual_key, *args)
        assert executable is not None, "Reverse cache miss"
        hits.append(dict(key=key, load_seconds=time.monotonic() - started, cached_compile_seconds=cold_seconds))
        return executable, cold_seconds

    def no_cold_reverse(backend, module, *args, **kwargs):
        assert str(module.operation.attributes["sym_name"]) != '"jit_reverse"', "Cold reverse compilation denied"
        return compile_and_load(backend, module, *args, **kwargs)

    compiler._cache_read = checked_cache
    compiler.backend_compile_and_load = no_cold_reverse

    started = time.monotonic()
    assert not output.exists()
    output.parent.mkdir(parents=True)
    report = dict(status="running", new_ocean_steps=0, scales=[], producer_sha256=sha256(Path(__file__)))

    def save(phase, **data):
        report.update(data, phase=phase, seconds=time.monotonic() - started)
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(output)

    def hashes(carry):
        return {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest() for name, value in carry.variables.items()}

    def topology(carry):
        return [np.asarray(carry.variables.get(name)).tobytes() for name in TOPOLOGY]

    def dot(left, right):
        terms = [
            np.sum(np.asarray(left[name], dtype=np.longdouble) * value, dtype=np.longdouble)
            for name, value in right.items()
        ]
        return np.sum(terms, dtype=np.longdouble)

    def close(a, b):
        return bool(np.isclose(a, b, rtol=spec["rtol"], atol=spec["atol"]))

    save("setup")
    config = dict(reference["config"], artifact_directory=str(output.parent))
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    prepared = ocean.prepared
    driver = CheckpointedIntegrator(prepared, terminal_objective=lambda carry: jnp.asarray(0.0))
    driver._memory_analysis = lambda *args: None
    zero_controls = jnp.zeros(16, dtype=jnp.float64)
    direction = zero_controls.at[12:16].set(jnp.asarray(localization["direction"], dtype=jnp.float64))
    initial, params = ocean.controls(zero_controls)
    params = prepared.validate_parameters(params)
    prepared.check_status(initial)
    floating = [name for name, value in initial.variables.items() if np.issubdtype(value.dtype, np.floating)]
    with np.load(frame["path"], allow_pickle=False) as archive:
        assert len(floating) == 124
        initial_matches = sum(np.array_equal(np.asarray(initial.variables.get(n)), archive["value_" + n]) for n in floating)
    seed = jax.tree.map(
        lambda value: jnp.zeros_like(value) if np.issubdtype(value.dtype, np.floating)
        else np.zeros(value.shape, dtype=jax.dtypes.float0),
        initial,
    )
    with np.load(window["path"], allow_pickle=False) as archive:
        weights = {name: archive["terminal_" + name].astype(np.longdouble) for name in floating}
        assert all(w.shape == initial.variables.get(n).shape and np.isfinite(w).all() for n, w in weights.items())
        seed = prepared.replace_variables(seed, **{n: jnp.asarray(archive["terminal_" + n]) for n in floating})

    save("ordinary", archived_input_floating_matches=initial_matches, input_floating_count=len(floating))
    ordinary = driver._forward(initial, params, {})[0]
    prepared.check_status(ordinary)
    baseline = hashes(ordinary)
    assert baseline == reference["ordinary_replay_variable_hashes"] and len(baseline) == 137
    initial_topology, final_topology = topology(initial), topology(ordinary)
    baseline_fields = {name: np.asarray(ordinary.variables.get(name)) for name in floating}
    del ordinary
    report["new_ocean_steps"] += 1

    save("cached_reverse")
    reverse = driver.value_and_grad(
        initial, parameters=params, n_steps=1, schedule=BinomialSchedule(1, ram_checkpoints=1), terminal_cotangent=seed,
    )
    assert len(hits) == 1 and hashes(reverse.final) == baseline and reverse.statistics["reverse_steps"] == 1
    adjoint = {n: np.asarray(reverse.gradient.variables.get(n)) for n in floating}
    assert all(np.isfinite(v).all() for v in adjoint.values())
    parameter_adjoint = jax.device_get(reverse.parameter_gradient)
    del reverse, seed
    report["new_ocean_steps"] += 2
    save("control_tangent", reverse_cache_hit=hits[0], bitwise_replay_fields=len(baseline))

    (control_primal, control_params), (tangent, dparams) = jax.jvp(ocean.controls, (zero_controls,), (direction,))
    assert hashes(control_primal) == hashes(initial)
    assert all(
        np.array_equal(params[n], control_params[n]) and not np.any(dparams[n])
        for n in params
    )
    direction_fields = {n: np.asarray(tangent.variables.get(n), dtype=np.longdouble) for n in floating}
    assert all(np.isfinite(v).all() for v in direction_fields.values())
    vjp = float(dot(adjoint, direction_fields))
    assert all(np.isfinite(v).all() for v in jax.tree.leaves(parameter_adjoint))
    active_inputs = [name for name, value in direction_fields.items() if np.any(value)]
    del adjoint, direction_fields, parameter_adjoint, control_primal
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    save("native_tangent", vjp=vjp, active_input_fields=active_inputs)

    def step(carry, parameters):
        return driver._forward(carry, parameters, {})[0]

    product = jax.jit(lambda c, p, dc, dp: jax.jvp(step, (c, p), (dc, dp)))
    primal, propagated = product(initial, params, tangent, dparams)
    jax.block_until_ready((primal, propagated))
    prepared.check_status(primal)
    primal_matches = sum(digest == baseline.get(name) for name, digest in hashes(primal).items())
    jvp = float(dot({n: np.asarray(propagated.variables.get(n)) for n in floating}, weights))
    report["new_ocean_steps"] += 1
    save("tangent_complete", jvp=jvp, tangent_primal_bitwise_fields=primal_matches, transpose_matches=close(jvp, vjp))
    assert primal_matches == len(baseline)
    del product, primal, propagated, tangent
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)

    def evaluate(scale):
        candidate, physical = ocean.controls(scale * direction)
        prepared.check_status(candidate)
        assert topology(candidate) == initial_topology
        assert all(np.array_equal(params[n], physical[n]) for n in params)
        final = step(candidate, params)
        prepared.check_status(final)
        assert topology(final) == final_topology
        changes = {n: np.asarray(final.variables.get(n), dtype=np.longdouble) - baseline_fields[n] for n in floating}
        assert all(np.isfinite(v).all() for v in changes.values())
        report["new_ocean_steps"] += 1
        return dot(changes, weights)

    plateau = False
    for scale in spec["scales"]:
        save("ordinary_differences")
        plus, minus = evaluate(scale), evaluate(-scale)
        centered = float((plus - minus) / (2 * np.longdouble(scale)))
        row = dict(scale=scale, plus_delta=float(plus), minus_delta=float(minus), centered=centered,
                   matches_jvp=close(centered, jvp), matches_vjp=close(centered, vjp))
        report["scales"].append(row)
        if len(report["scales"]) > 1:
            previous = report["scales"][-2]
            stability = abs(previous["centered"] - centered)
            tolerance = (spec["atol"] + spec["rtol"] * abs(jvp)) / 4
            plateau = all(s["matches_jvp"] and s["matches_vjp"] for s in (row, previous)) and stability < tolerance
        if plateau:
            break
    passed = close(jvp, vjp) and plateau
    save("complete", status="passed" if passed else "failed", independent_plateau=plateau,
         gpu_allocator=jax.devices("gpu")[0].memory_stats())
    print(json.dumps({k: report[k] for k in ("status", "jvp", "vjp", "scales")}), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
