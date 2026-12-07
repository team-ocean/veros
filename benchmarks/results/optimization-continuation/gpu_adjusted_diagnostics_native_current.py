"""Check ordinary native adjusted diagnostics in the GPU callback context."""

from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
import faulthandler

os.environ["JAX_PLATFORMS"] = "cuda,cpu"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(Path(".cache/optimization-debug/resume/jax-gpu").resolve())
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).resolve().parent
output = root / "gpu-adjusted-diagnostics-native-current.json"
assert not output.exists()
started = time.perf_counter()
fixture = Path("test/adjusted_geometry_reference_test.py")
spec = importlib.util.spec_from_file_location("native_adjusted_fixture", fixture)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
report = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    fixture=dict(path=str(fixture.resolve()), sha256=hashlib.sha256(fixture.read_bytes()).hexdigest()),
    provenance=collect(dict(setup="adjusted_basin", device="gpu"), source_directory=root / (output.stem + "-sources")),
    scope="Tiny native partial-cell equilibrium with ordinary public full-state, stability and sensitivity "
    "diagnostics. This tests callback device placement, not a complete geometry or global adjusted case.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
faulthandler.dump_traceback_later(45, repeat=True)
from veros.adjustment import ImplicitResponse
from veros.ocean_response import OceanMap

for name in ("initial", "mapping", "product", "transpose"):
    original = getattr(OceanMap, name)

    def measured(self, *args, _original=original, _name=name, **kwargs):
        report.setdefault("events", []).append(
            dict(
                method=_name,
                status="started",
                seconds=time.perf_counter() - started,
                device=str(jax.config.jax_default_device),
            )
        )
        save()
        value = _original(self, *args, **kwargs)
        jax.block_until_ready(value)
        report["events"].append(dict(method=_name, status="complete", seconds=time.perf_counter() - started))
        save()
        return value

    setattr(OceanMap, name, measured)
original_diagnostics = ImplicitResponse.diagnostics


def diagnostics(self, inputs):
    report["diagnostics_context"] = str(jax.config.jax_default_device)
    report["primal_roots"] = [dict(residual=row["residual"], converged=row["converged"]) for row in self.cache.values()]
    report["phase"] = "diagnostics_context"
    save()
    current = jax.config.jax_default_device
    if current is not None and current.platform != "gpu":
        raise RuntimeError("Adjusted diagnostics callback executes on CPU for the GPU model")
    return original_diagnostics(self, inputs)


ImplicitResponse.diagnostics = diagnostics
original_transformed = ImplicitResponse.transformed


def prime_native_solution(self, example_inputs, observation_shape):
    report["phase"] = "ordinary_native_solution"
    save()
    with jax.default_device(jax.devices("gpu")[0]):
        solution = self._solution(example_inputs)
        self.product(
            solution["state"],
            np.asarray(example_inputs),
            np.sin(np.arange(solution["state"].size) + 1),
            np.zeros_like(np.asarray(example_inputs)),
        )
    assert solution["converged"]
    report["ordinary_native_root"] = dict(
        residual=solution["residual"], converged=solution["converged"], seconds=time.perf_counter() - started
    )
    report["phase"] = "public_cached_primal_and_diagnostics"
    save()
    return original_transformed(self, example_inputs, observation_shape)


ImplicitResponse.transformed = prime_native_solution
try:
    ocean = module.owner()
    assert all(device.platform == "gpu" for device in ocean.initial.variables.temp.devices())
    report["phase"] = "equilibrium_diagnostics"
    save()
    observer = lambda carry: jnp.mean(carry.variables.temp[2:-2, 2:-2, :, carry.variables.tau])
    result = ocean.prepared.equilibrium_response(
        ocean.initial,
        observe=observer,
        tolerance=1e-9,
        ram_checkpoints=4,
    )
    diagnostics = {
        name: float(result[name])
        for name in ("residual", "spectral_radius", "stability_residual", "sensitivity_residual")
    }
    assert np.isfinite(list(diagnostics.values())).all()
    assert result["residual_kind"] == "full_state" and diagnostics["residual"] < 1e-9
    margin = 1 - diagnostics["spectral_radius"]
    assert margin > 0 and diagnostics["stability_residual"] < min(1e-5, margin)
    assert diagnostics["sensitivity_residual"] < 1e-5
    assert np.isfinite(result["observations"]).all()
    ImplicitResponse.transformed = original_transformed

    def compiled_diagnostics():
        current = ocean.prepared.equilibrium_response(
            ocean.initial, observe=observer, tolerance=1e-9, ram_checkpoints=4
        )
        return tuple(
            current[name]
            for name in ("observations", "residual", "spectral_radius", "stability_residual", "sensitivity_residual")
        )

    compiled = jax.jit(compiled_diagnostics)()
    expected = tuple(
        result[name]
        for name in ("observations", "residual", "spectral_radius", "stability_residual", "sensitivity_residual")
    )
    for actual, wanted in zip(compiled, expected):
        np.testing.assert_allclose(actual, wanted, rtol=1e-10, atol=1e-12)
    report["jit_diagnostics_verified"] = True
    report.update(status="passed", diagnostics=diagnostics, phase="complete")
except Exception as error:
    report.update(status="error", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
faulthandler.cancel_dump_traceback_later()
save()
print(dict(status=report["status"], seconds=report["seconds"], error=report.get("error")))
