"""Audit and compare bounded Newton solves at the longer-prepared global state."""

from pathlib import Path
import ast
import hashlib
import json
import os
import sys
import time
import traceback

root = Path(__file__).resolve().parent
paths = [root / name for name in (
    "global-equilibrium-forward-preparation-deterministic-gpu/result.json",
    "equilibrium-forward-preparation-verification.json",
    "current-global-source-compatibility.json",
    "global-seasonal-residual-fields.json",
    "global_equilibrium_polynomial_correction_gpu.py",
)]
preparation, verification, compatibility, partition = [json.loads(path.read_text()) for path in paths[:4]]
assert preparation["status"] == "measured" and verification["status"] == compatibility["status"] == "passed"
for record in compatibility["sources"]:
    assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["after_sha256"]
assert "xla_gpu_deterministic_ops" not in os.environ.get("XLA_FLAGS", "")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true"
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure
configure("gpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.adjustment import ImplicitResponse
from veros.ocean_response import OceanMap
import veros.checkpointing as checkpointing

helper = next(node for node in ast.parse(paths[-1].read_text()).body
              if isinstance(node, ast.FunctionDef) and node.name == "correction")
exec(compile(ast.Module(body=[helper], type_ignores=[]), str(paths[-1]), "exec"), globals())
directory = root / "global-equilibrium-prepared-linear-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
config = dict(preparation["config"], artifact_directory=str(directory))
report = dict(
    status="running", config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    provenance=collect(config, source_directory=directory / "sources"),
    ordinary_maps=0, field_audit=[], methods=[], completed_case=False,
    tolerance_parameter=1e-11, root_acceptance_threshold=1e-12,
    scope="Use the saved state after 3,600 additional steady-map relaxations. Require exact first-map replay "
          "and two passing full-field paired-difference scales before equal 120-product-budget native and "
          "fourth-degree polynomial GMRES solves, each starting from zero. Retain original full native "
          "residual <0.1 Newton admission and sixteen-halving Armijo gates. Save native products for independent "
          "residual reconstruction. A Newton step is not a root, stability, sensitivity or physical acceptance.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def reject(*args, **kwargs):
    raise AssertionError("This probe must not execute an implicit response or checkpoint adjoint")


ImplicitResponse.__init__ = checkpointing.CheckpointStore.__init__ = reject
save()
try:
    ocean = ResearchOcean(config, CASES["geometry_equilibrium"])
    from veros import runtime_settings
    for name, expected in compatibility["runtime_requirements"].items():
        assert getattr(runtime_settings, name) == expected, name
    assert "veros.core.external.solvers.petsc_jax" not in sys.modules
    _, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    model = OceanMap(ocean.prepared, parameters, ocean.observe, period_steps=1, phases=(), ram_checkpoints=4)
    restart = preparation["samples"][-1]["packed_state"]
    assert hashlib.sha256(Path(restart["path"]).read_bytes()).hexdigest() == restart["sha256"]
    report["restart"] = restart
    with np.load(restart["path"]) as data:
        state, inputs, expected = data["state"], data["inputs"], data["value"]
    mask = np.asarray(model.active_state_mask(inputs))
    native_mapping = model.mapping

    def mapping(x):
        result = np.asarray(native_mapping(x, inputs))
        report["ordinary_maps"] += 1
        assert np.isfinite(result).all()
        return result

    mapped = mapping(state)
    report["restart_map_bitwise_equal"] = bool(np.array_equal(mapped, expected))
    save()
    assert report["restart_map_bitwise_equal"]
    rhs = mapped - state
    report["initial_state_residual"] = float(np.max(abs(rhs)))
    calls = 0

    def apply_a(vector):
        global calls
        calls += 1
        result = np.asarray(model.product(state, inputs, vector, np.zeros_like(inputs)))
        assert np.isfinite(result).all()
        return result

    direction = rhs / np.linalg.norm(rhs)
    product = apply_a(direction)
    for epsilon in (1e-4, 1e-5, 1e-6, 1e-7):
        if sum(all(field["passed"] for field in row["fields"]) for row in report["field_audit"]) >= 2:
            break
        plus, minus = mapping(state + epsilon * direction), mapping(state - epsilon * direction)
        secant = (plus - minus) / (2 * epsilon)
        row, offset = dict(epsilon=epsilon, fields=[]), 0
        for field in partition["fields"]:
            count = field["coordinates"]
            expected_field, actual = product[offset:offset + count], secant[offset:offset + count]
            error, norm = float(np.linalg.norm(actual - expected_field)), float(np.linalg.norm(expected_field))
            row["fields"].append(dict(field=field["field"], error=error, tangent_norm=norm,
                                      passed=bool(np.isfinite(actual).all() and error <= 2e-3 * norm + 1e-8)))
            offset += count
        assert offset == state.size
        report["field_audit"].append(row)
        save()
    report["native_product_verified"] = sum(
        all(field["passed"] for field in row["fields"]) for row in report["field_audit"]) >= 2
    if report["native_product_verified"]:
        for degree in (1, 4):
            report["phase"] = f"degree_{degree}"
            save()
            before, began = calls, time.perf_counter()
            candidate, diagnostics = correction(apply_a, rhs, np.zeros_like(rhs), mask, degree)
            native_product = apply_a(candidate)
            target = directory / f"degree-{degree}.npz"
            np.savez_compressed(target, solution=candidate, native_product=native_product, rhs=rhs)
            diagnostics.update(native_products=calls - before, seconds=time.perf_counter() - began, line_search=[],
                               arrays=dict(path=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
            report["methods"].append(diagnostics)
            save()
            if diagnostics["newton_admission"]:
                for power in range(16):
                    trial = state + 0.5 ** power * candidate
                    try:
                        value = mapping(trial)
                    except RuntimeError as error:
                        diagnostics["line_search"].append(dict(power=power, error=str(error)))
                        continue
                    residual = float(np.max(abs(trial - value)))
                    accepted = residual < (1 - 1e-4 * 0.5 ** power) * report["initial_state_residual"]
                    diagnostics["line_search"].append(dict(power=power, residual=residual, accepted=accepted))
                    if accepted:
                        target = directory / f"degree-{degree}-accepted.npz"
                        np.savez_compressed(target, state=trial, value=value, inputs=inputs)
                        diagnostics["accepted_state"] = dict(path=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest())
                        break
                    save()
            save()
    assert "veros.core.external.solvers.petsc_jax" not in sys.modules
    report.update(status="measured", phase="complete", native_products=calls)
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
