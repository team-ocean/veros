"""Measure cold executable generation for the published full-carry reverse."""

import gzip
import hashlib
import json
from pathlib import Path
import resource
import sys
import time


from benchmarks.ad_demos.baseline import configure

configure("gpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from benchmarks.ad_demos.matrix import CASES  # noqa: E402
from benchmarks.ad_demos.research_ocean import ResearchOcean  # noqa: E402
from veros.checkpointing import CheckpointedIntegrator  # noqa: E402
from veros.core.special import tdma_  # noqa: E402


def main(output, expected_ir):
    assert not output.exists()
    output.parent.mkdir(parents=True)
    started = time.monotonic()
    assert jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    report = dict(
        status="running",
        phase="setup",
        producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )

    def save():
        report["seconds"] = time.monotonic() - started
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(output)

    save()
    config = dict(
        setup="global_4deg",
        mode="study",
        physics="default",
        device="gpu",
        spinup_steps=0,
        neutral_policy="nonstable",
        artifact_directory=str(output.parent),
    )
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    initial, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    parameters = ocean.prepared.validate_parameters(parameters)
    driver = CheckpointedIntegrator(ocean.prepared, terminal_objective=lambda carry: jnp.asarray(0.0))
    report.update(setup_seconds=time.monotonic() - started, phase="terminal_trace")
    save()

    phase_started = time.monotonic()
    _, (adjoint_shape, parameter_shape) = jax.eval_shape(driver._terminal, initial, parameters)
    report.update(terminal_trace_seconds=time.monotonic() - phase_started, phase="reverse_trace")
    save()

    phase_started = time.monotonic()
    args = initial, parameters, {}, adjoint_shape
    carry_gradient, parameter_gradient, _ = jax.eval_shape(driver._reverse, *args)
    assert jax.tree.structure(carry_gradient) == jax.tree.structure(adjoint_shape)
    assert jax.tree.leaves(carry_gradient) == jax.tree.leaves(adjoint_shape)
    assert parameter_gradient == parameter_shape
    report.update(
        reverse_trace_seconds=time.monotonic() - phase_started,
        variables=len(carry_gradient.variables.fields()),
        parameter_leaves=len(jax.tree.leaves(parameter_gradient)),
        phase="reverse_lowering",
    )
    save()

    phase_started = time.monotonic()
    lowered = driver._reverse.lower(*args)
    report.update(reverse_lowering_seconds=time.monotonic() - phase_started, phase="stablehlo_accounting")
    save()
    phase_started = time.monotonic()
    ir = str(lowered.compiler_ir(dialect="stablehlo")).encode()
    assert driver._reverse._cache_size() == 0
    report.update(
        stablehlo_sha256=hashlib.sha256(ir).hexdigest(),
        stablehlo_bytes=len(ir),
        stablehlo_accounting_seconds=time.monotonic() - phase_started,
        native_trajectory_steps=0,
        reverse_executions=0,
    )
    save()
    assert report["stablehlo_sha256"] == expected_ir, "Different reverse graph"
    (output.parent / "reverse.stablehlo.mlir.gz").write_bytes(gzip.compress(ir, mtime=0))
    report["phase"] = "compile"
    save()
    phase_started = time.monotonic()
    cpu_started = time.process_time()
    compiled = lowered.compile()
    report.update(
        compile_seconds=time.monotonic() - phase_started,
        compile_cpu_seconds=time.process_time() - cpu_started,
        compiler_worker_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        phase="executable_inspection",
    )
    save()
    executable = compiled.runtime_executable()
    assert executable is not None
    report.update(status="measured", phase="complete", reverse_compilations=1)
    save()
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
