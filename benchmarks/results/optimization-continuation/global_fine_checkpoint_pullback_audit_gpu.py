"""Measure one current native refined global checkpoint reverse step."""

from pathlib import Path
import gc
import hashlib
import json
import os
import time
import traceback

os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.90", JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.geometry_reference import RefinedGeometry
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.checkpointing import BinomialSchedule, CheckpointedIntegrator

root = Path(__file__).resolve().parent
paths = [root / name for name in ("geometry-trajectory-rollout-frontier/result.json", "global-wet-storage-verification-current.json", "geometry-trajectory-validation-resume/result.json")]
frontier, support, settings_parent = [json.loads(path.read_text()) for path in paths]
assert frontier["status"] == "measured" and support["status"] == "passed"
record = next(row for row in frontier["snapshots"] if row["model"] == "fine" and row["role"] == "base")
assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
for name in ("benchmarks/ad_demos/geometry_reference.py", "benchmarks/ad_demos/grid_reference.py", "veros/core/geometry.py", "veros/core/numerics.py"):
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == frontier["provenance"]["source_sha256"][name], name
directory = root / "global-fine-checkpoint-pullback-audit-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
config = dict(frontier["config"], device="gpu", artifact_directory=str(directory))
started = time.perf_counter()
report = dict(status="running", config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths], restart=record, provenance=collect(config, source_directory=directory / "sources"), completed_case=False, new_ocean_steps=0, scope="Independent current native fine-grid JVP and paired-forward checks of the saved full checkpoint pullback. Use the preserved geometry direction and two relative mixing-parameter directions, without another reverse solve. Retain the original transpose and finite-difference tolerances. This validates only the stated one-step scalar objective and directions, not a full geometry case.")


def save():
    report["seconds"] = time.perf_counter()-started
    write_result(output, report)


save()
try:
    report["phase"] = "refined_setup"
    save()
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    assert not ocean.sim.state.settings.enable_tke_positive_diffusion
    for name, value in settings_parent["native_model_settings"].items():
        assert dict(ocean.sim.state.settings.items())[name] == value, name
    jax.clear_caches()
    gc.collect()
    reference = RefinedGeometry(ocean, 2)
    report["fine_settings"] = dict(reference.simulation.state.settings.items())
    report["phase"] = "restore_exact_native_carry"
    save()
    with np.load(record["path"]) as archive:
        assert set(archive.files) == set(reference.template.variables.fields())
        carry = reference.prepared.replace_variables(reference.template, **{name: jnp.asarray(archive[name]) for name in archive.files})
    reference.prepared.check_status(carry)
    parameters = {name: jnp.asarray(getattr(ocean.sim.state.settings, name), dtype=jnp.float64) for name in ("K_iso_0", "c_k")}
    report["runtime_parameters"] = {name: float(value) for name, value in parameters.items()}
    jax.block_until_ready((carry, parameters))
    report["state_bytes"] = sum(leaf.size*leaf.dtype.itemsize for leaf in jax.tree.leaves(carry))
    report["fine_dt_seconds"] = reference.simulation.state.settings.dt_tracer
    report["restart_time_seconds"] = float(carry.variables.time)
    jax.clear_caches()
    gc.collect()
    report["phase"] = "native_checkpoint_reverse"
    save()
    driver = CheckpointedIntegrator(reference.prepared, terminal_objective=lambda state: jnp.mean(state.variables.temp[..., state.variables.tau]))

    parent_path = root / "global-fine-checkpoint-vjp-gpu-expanded-allocator/result.json"
    parent = json.loads(parent_path.read_text())
    assert parent["status"] == "measured"
    report["pullback_parent"] = dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest())
    for name, digest in parent["provenance"]["source_sha256"].items():
        if name.startswith("veros/") or name.startswith("benchmarks/ad_demos/") and not name.endswith("/triage.py"):
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    tangent_record = next(row for row in frontier["snapshots"] if row["model"] == "fine" and row["role"] == "tangent")
    for item in (tangent_record, parent["physical_cotangent"]):
        assert hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() == item["sha256"]
    report["direction_source"] = tangent_record
    shape = jax.eval_shape(driver._terminal, carry, parameters)[1][0]
    zero = jax.tree.map(lambda leaf: np.zeros(leaf.shape, dtype=leaf.dtype) if leaf.dtype == jax.dtypes.float0 else jnp.zeros(leaf.shape, dtype=leaf.dtype), shape)
    with np.load(tangent_record["path"]) as archive:
        expected = {name for name, leaf in zero.variables.items() if leaf.dtype != jax.dtypes.float0}
        assert set(archive.files) == expected
        geometry = {name: archive[name] for name in archive.files if np.any(archive[name])}
    with np.load(parent["physical_cotangent"]["path"]) as archive:
        gradient = {name: archive[name] for name in archive.files}
    tangent_step = jax.jit(lambda c, p, dc, dp: jax.jvp(lambda c, p: reference.prepared.step(c, parameters=p)[0], (c, p), (dc, dp)))
    terminal = jax.jit(lambda state: jnp.mean(state.variables.temp[..., state.variables.tau]))
    cases = [("saved_geometry_direction", geometry, {name: jnp.zeros_like(value) for name, value in parameters.items()}, (1e-5, 1e-7))]
    for selected in parameters:
        cases.append((selected, {}, {name: value if name == selected else jnp.zeros_like(value) for name, value in parameters.items()}, (1e-3, 1e-4)))
    report["checks"], report["directions"] = [], []
    report["phase"] = "independent_native_products"
    save()
    for label, changes, dp, epsilons in cases:
        tangent = reference.prepared.replace_variables(zero, **{name: jnp.asarray(value) for name, value in changes.items()})
        following, product = tangent_step(carry, parameters, tangent, dp)
        reference.prepared.check_status(following)
        value, derivative = jax.jvp(terminal, (following,), (product,))
        value, derivative = float(value), float(derivative)
        terms = {name: float(np.sum(gradient[name].astype(np.longdouble)*direction.astype(np.longdouble), dtype=np.longdouble)) for name, direction in changes.items()}
        terms.update({"parameter_"+name: float(np.asarray(gradient["parameter_"+name], dtype=np.longdouble)*np.asarray(direction, dtype=np.longdouble)) for name, direction in dp.items()})
        contraction = float(np.sum(np.asarray(list(terms.values()), dtype=np.longdouble), dtype=np.longdouble))
        row = dict(name=label, value=value, jvp=derivative, saved_pullback_contraction=contraction, contraction_terms=terms, finite_differences=[])
        report["directions"].append(row)
        report["checks"].append(dict(name=label+" primal", passed=bool(np.isclose(value,parent["value"],rtol=1e-10,atol=1e-9))))
        report["checks"].append(dict(name=label+" transpose", passed=bool(np.isfinite(derivative) and np.isclose(derivative,contraction,rtol=1e-5,atol=1e-9))))
        report["new_ocean_steps"] += 1
        del following, product, tangent
        for epsilon in epsilons:
            values = []
            for sign in (1,-1):
                shifted = reference.prepared.replace_variables(carry, **{name: getattr(carry.variables,name)+sign*epsilon*jnp.asarray(direction) for name,direction in changes.items()})
                shifted_parameters = {name: parameters[name]+sign*epsilon*dp[name] for name in parameters}
                following = reference.prepared.step(shifted,parameters=shifted_parameters)[0]
                reference.prepared.check_status(following)
                values.append(float(terminal(following)))
                report["new_ocean_steps"] += 1
                del shifted, following
            finite_difference = (values[0]-values[1])/(2*epsilon)
            row["finite_differences"].append(dict(epsilon=epsilon,plus=values[0],minus=values[1],derivative=finite_difference,passed=bool(np.isfinite(finite_difference) and np.isclose(finite_difference,derivative,rtol=2e-3,atol=1e-8))))
            save()
        report["checks"].append(dict(name=label+" two-scale plateau",passed=all(sample["passed"] for sample in row["finite_differences"])))
        save()
    report.update(status="passed" if all(check["passed"] for check in report["checks"]) else "failed",phase="complete",completed_derivative_audit=True)
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
