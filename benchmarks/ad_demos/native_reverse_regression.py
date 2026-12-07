"""Check a full native ocean reverse against independent mixing-column solves."""

import argparse
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import time


def run(output, *, reverse_backend_optimization_level=None, checkpoint_storage=None):
    from .baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from veros.checkpointing import BinomialSchedule, CheckpointedIntegrator
    from .matrix import CASES
    from .provenance import collect
    from .research_ocean import ResearchOcean

    assert jax.default_backend() == "gpu"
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
    if reverse_backend_optimization_level is not None:
        config["reverse_backend_optimization_level"] = reverse_backend_optimization_level
    if checkpoint_storage is not None:
        config["checkpoint_storage"] = checkpoint_storage
    report = dict(
        status="running",
        config=config,
        provenance=collect(config, source_directory=output.parent / "sources"),
        producer=dict(path=__file__, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    )

    def save():
        report["seconds"] = time.perf_counter() - started
        output.write_text(json.dumps(report, indent=2) + "\n")

    output.parent.mkdir(parents=True, exist_ok=True)
    save()
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    initial, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    report["phase"] = "ordinary"
    save()
    ordinary = ocean.prepared.step(initial, parameters=parameters)[0]
    jax.block_until_ready(ordinary)
    ocean.prepared.check_status(ordinary)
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
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    report["phase"] = "native_reverse"
    save()
    from .finite_response import checkpoint_compilation_options, checkpoint_storage_options

    driver = CheckpointedIntegrator(
        ocean.prepared,
        terminal_objective=lambda carry: jnp.asarray(0.0),
        **checkpoint_compilation_options(config),
    )
    report["reverse_compiler_options"] = driver.reverse_compiler_options
    result = driver.value_and_grad(
        initial,
        n_steps=1,
        schedule=BinomialSchedule(1, ram_checkpoints=1),
        parameters=parameters,
        terminal_cotangent=seed,
        **checkpoint_storage_options(config),
    )
    gradient = result.gradient
    report["checkpoint_statistics"] = result.statistics
    jax.block_until_ready(gradient)
    ocean.prepared.check_status(result.final)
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
        rtol=1e-5,
        atol=1e-9,
        completed_case=False,
        scope="Full native checkpoint reverse, with both tracer seeds and all carry/parameter gradients retained. Two history derivatives have independent dense Redi/vertical transpose references from the actual ordinary endpoint. This is a native regression, not a full scientific program.",
    )
    save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reverse-backend-optimization-level", type=int, choices=(0,))
    parser.add_argument("--checkpoint-storage", choices=("host", "device"))
    args = parser.parse_args()
    assert not args.output.exists(), "Preserve earlier regression evidence"
    report = run(
        args.output,
        reverse_backend_optimization_level=args.reverse_backend_optimization_level,
        checkpoint_storage=args.checkpoint_storage,
    )
    print(json.dumps(dict(status=report["status"], samples=report["samples"], seconds=report["seconds"])))
    raise SystemExit(report["status"] != "passed")


if __name__ == "__main__":
    main()
