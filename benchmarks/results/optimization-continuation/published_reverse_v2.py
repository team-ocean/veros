"""Check the published research stack with the archived native reverse oracle."""

import argparse
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import time


def run(output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from veros.checkpointing import BinomialSchedule, CheckpointedIntegrator
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.provenance import collect
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros import runtime_settings
    from veros.core.special import tdma_, tdma_cuda_

    assert jax.default_backend() == "gpu"
    assert runtime_settings.use_special_tdma and tdma_.HAS_GPU_EXT
    started = time.perf_counter()
    config = dict(
        setup="global_4deg",
        mode="study",
        physics="default",
        device="gpu",
        steps=None,
        spinup_steps=0,
        neutral_policy="nonstable",
        ram_checkpoints=1,
        disk_checkpoints=0,
        artifact_directory=str(output.parent),
        xla_flags=os.environ.get("XLA_FLAGS", ""),
    )
    report = dict(
        status="running",
        config=config,
        provenance=collect(config, source_directory=output.parent / "sources"),
        producer=dict(path=__file__, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        gpu_extension=dict(
            path=tdma_cuda_.__file__, sha256=hashlib.sha256(Path(tdma_cuda_.__file__).read_bytes()).hexdigest()
        ),
        reverse_compiler_options=None,
    )

    def save():
        report["seconds"] = time.perf_counter() - started
        output.write_text(json.dumps(report, indent=2) + "\n")

    output.parent.mkdir(parents=True, exist_ok=True)
    save()
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    initial, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    parameters = ocean.prepared.validate_parameters(parameters)
    driver = CheckpointedIntegrator(ocean.prepared, terminal_objective=lambda carry: jnp.asarray(0.0))
    # The diagnostic records peak process and device use without a separate XLA memory profiling compile.
    driver._memory_analysis = lambda *args: None
    report["phase"] = "ordinary"
    report["setup_seconds"] = time.perf_counter() - started
    save()
    ordinary_started = time.perf_counter()
    ordinary = driver._forward(initial, parameters, {})[0]
    jax.block_until_ready(ordinary)
    ocean.prepared.check_status(ordinary)
    def hashes(carry):
        return {
            name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest() for name, value in carry.variables.items()
        }
    ordinary_hashes = hashes(ordinary)
    zero = jax.tree.map(
        lambda value: (
            jnp.zeros_like(value)
            if np.issubdtype(value.dtype, np.floating)
            else np.zeros(value.shape, dtype=jax.dtypes.float0)
        ),
        initial,
    )
    phase = np.arange(np.prod(initial.variables.temp.shape)).reshape(initial.variables.temp.shape) / 17
    seed = ocean.prepared.replace_variables(zero, temp=jnp.asarray(np.cos(phase)), salt=jnp.asarray(np.sin(phase)))
    expected = []
    vs = ordinary.variables
    dt, ab = ocean.sim.state.settings.dt_tracer, ocean.sim.state.settings.AB_eps
    for field, index, tracer in (("dtemp", (87, 29, 5, 0), "temp"), ("dsalt", (82, 33, 12, 0), "salt")):
        x, y, z, history = index
        assert history == int(initial.variables.taum1)
        bottom = int(initial.variables.kbot[x, y]) - 1
        assert z >= bottom and 2 < x < vs.temp.shape[0] - 3
        width = np.asarray(vs.dzt) * np.where(np.asarray(vs.maskT[x, y]), np.asarray(vs.hfacT[x, y]), 1)
        spacing = np.asarray(vs.dzw)
        matrices = []
        for diffusivity in (vs.K_33[x, y], vs.kappaH[x, y]):
            delta = np.zeros_like(width)
            delta[:-1] = dt / spacing[:-1] * np.asarray(diffusivity)[:-1]
            lower = np.zeros_like(width)
            lower[1:] = -delta[:-1] / width[1:]
            diagonal = np.ones_like(width)
            diagonal[1:] = 1 + (delta[1:] + delta[:-1]) / width[1:]
            diagonal[bottom] = 1 + delta[bottom] / width[bottom]
            upper = -delta / width
            lower[: bottom + 1], upper[:bottom], diagonal[:bottom] = 0, 0, 1
            matrices.append(np.diag(diagonal) + np.diag(lower[1:], -1) + np.diag(upper[:-1], 1))
        terminal = np.asarray(getattr(seed.variables, tracer))[x, y, :, int(initial.variables.taup1)]
        gradient = -(0.5 + ab) * dt * np.linalg.solve(matrices[0].T, np.linalg.solve(matrices[1].T, terminal))[z]
        expected.append(dict(field=field, index=list(index), independent_dense_transpose=float(gradient)))
    del ordinary, vs, zero
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    report["ordinary_seconds"] = time.perf_counter() - ordinary_started
    report["ordinary_forward_signatures"] = driver._forward._cache_size()
    report["ordinary_variable_hashes"] = ordinary_hashes
    report["independent_samples"] = expected
    report["phase"] = "native_reverse"
    save()
    reverse_started = time.perf_counter()
    result = driver.value_and_grad(
        initial,
        n_steps=1,
        schedule=BinomialSchedule(1, ram_checkpoints=1),
        parameters=parameters,
        terminal_cotangent=seed,
    )
    gradient = result.gradient
    report["checkpoint_statistics"] = result.statistics
    jax.block_until_ready(gradient)
    ocean.prepared.check_status(result.final)
    assert hashes(result.final) == ordinary_hashes
    assert result.statistics["forward_signatures"] == report["ordinary_forward_signatures"] == 1
    report["reverse_seconds"] = time.perf_counter() - reverse_started
    for sample in expected:
        sample["native_adjoint"] = float(
            np.asarray(getattr(gradient.variables, sample["field"]))[tuple(sample["index"])]
        )
        sample["passed"] = bool(
            np.isclose(sample["native_adjoint"], sample["independent_dense_transpose"], rtol=1e-5, atol=1e-9)
        )
    report.update(
        status="passed" if all(row["passed"] for row in expected) else "failed",
        phase="complete",
        samples=expected,
        differentiated_floating_carry_fields=sum(
            np.issubdtype(value.dtype, np.floating) for _, value in initial.variables.items()
        ),
        ordinary_replay_variable_hashes=ordinary_hashes,
        gpu_allocator=jax.devices("gpu")[0].memory_stats(),
        rtol=1e-5,
        atol=1e-9,
        completed_case=False,
        scope="One full native checkpoint reverse on the published stack. Both selected history derivatives use the archived independent dense transpose calculations with this run's ordinary mixing coefficients.",
    )
    save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), "Preserve earlier regression evidence"
    report = run(args.output)
    print(json.dumps(dict(status=report["status"], samples=report["samples"], seconds=report["seconds"])))
    raise SystemExit(report["status"] != "passed")


if __name__ == "__main__":
    main()
