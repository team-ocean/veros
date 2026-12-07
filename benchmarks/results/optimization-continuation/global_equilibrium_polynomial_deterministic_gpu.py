"""Refine a source-bound native polynomial correction under the original Newton gate."""

from pathlib import Path
import hashlib
import json
import os
import sys
import time
import traceback


def correction(apply_a, rhs, previous, mask, degree, budget=120):
    from scipy.sparse.linalg import LinearOperator, gmres

    norm = lambda value: float(np.max(np.abs(value), initial=0))
    assert not np.any(rhs[~mask]) and not np.any(previous[~mask])
    residual = rhs-previous+apply_a(previous)
    transformed_rhs, term = residual.copy(), residual.copy()
    for _ in range(degree-1):
        term = apply_a(term)
        transformed_rhs += term

    def apply(vector):
        full = np.zeros_like(rhs)
        full[mask] = vector
        mapped = full
        for _ in range(degree):
            mapped = apply_a(mapped)
        return (full-mapped)[mask]

    scale = norm(transformed_rhs)
    assert np.isfinite(scale) and scale > 0
    history = []
    restart = min(int(mask.sum()), budget//degree)
    operator = LinearOperator((int(mask.sum()),)*2, matvec=apply, dtype=rhs.dtype)
    delta, info = gmres(operator, transformed_rhs[mask]/scale, restart=restart, maxiter=1, rtol=1e-3, atol=1e-12, callback=lambda value: history.append(float(value)), callback_type="pr_norm")
    candidate = previous.copy()
    candidate[mask] += scale*delta
    error = norm(candidate-apply_a(candidate)-rhs)/norm(rhs)
    return candidate, dict(degree=degree, restart=restart, info=int(info), native_residual=error, callback_residuals=history, newton_admission=bool(np.isfinite(error) and error < 0.1), sensitivity_gate=bool(info == 0 and np.isfinite(error) and error < 1e-5))

assert 'xla_gpu_deterministic_ops' not in os.environ.get('XLA_FLAGS','')
os.environ['XLA_FLAGS']=os.environ.get('XLA_FLAGS','')+' --xla_gpu_deterministic_ops=true'
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.adjustment import ImplicitResponse
from veros.ocean_response import OceanMap

root = Path(__file__).resolve().parent
paths = [root / name for name in ("geometry-equilibrium-gpu-current/result.json", "geometry-equilibrium-gpu-current/progress.json", "global-seasonal-residual-fields.json")]
preparation, progress, partition = [json.loads(path.read_text()) for path in paths]
compatibility_path = root / "current-global-source-compatibility.json"
compatibility = json.loads(compatibility_path.read_text())
assert compatibility["status"] == "passed"
for record in compatibility["sources"]:
    assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["after_sha256"], record["path"]
paths.append(compatibility_path)
linear = progress["engines"][0]["completed_linear_solves"][0]
checkpoint = linear["checkpoint"]
restart = dict(packed_state=checkpoint)
directory = root / "global-equilibrium-polynomial-deterministic-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
pilot_path = root / "global-equilibrium-polynomial-correction-gpu/result.json"
pilot = json.loads(pilot_path.read_text())
assert pilot["status"] == "measured" and pilot["native_product_verified"]
assert hashlib.sha256(Path(pilot["producer"]["path"]).read_bytes()).hexdigest() == pilot["producer"]["sha256"]
paths.append(pilot_path)
started = time.perf_counter()
config = dict(preparation["config"], artifact_directory=str(directory),execution_variant="deterministic",xla_flags=os.environ["XLA_FLAGS"])
report = dict(status="running", config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths], provenance=collect(config, source_directory=directory / "sources"), period_steps=1, restart=restart["packed_state"], samples=[], ordinary_maps=0, completed_case=False, scope="Up to four further 120-product-budget fourth-degree corrections of the saved polynomial candidate. Use process-local deterministic-XLA execution, repeat the full-field product audit on this variant, verify the saved native residual, and stop at the first candidate admitted by the original 0.1 native Newton residual gate. Apply the unchanged sixteen-halving Armijo search and save accepted state. This is a bounded correction refinement, not a converged root, sensitivity, spectrum or matrix case.")


def save():
    report["seconds"] = time.perf_counter()-started
    write_result(output, report)


def reject(*args, **kwargs):
    raise AssertionError("Native map-product audit must not construct an implicit response")


import veros.checkpointing as checkpointing
checkpointing.CheckpointStore.__init__ = reject
ImplicitResponse.__init__ = reject
save()
try:
    ocean = ResearchOcean(config, CASES["geometry_equilibrium"])
    from veros import runtime_settings
    for name, expected in compatibility["runtime_requirements"].items():
        assert getattr(runtime_settings, name) == expected, name
    assert "veros.core.external.solvers.petsc_jax" not in sys.modules
    _, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    model = OceanMap(ocean.prepared, parameters, ocean.observe, period_steps=1, phases=(), ram_checkpoints=4)
    for record in (checkpoint,):
        assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
    with np.load(restart["packed_state"]["path"]) as archive:
        state = archive["state"]
    with np.load(checkpoint["path"]) as archive:
        inputs = archive["inputs"]
    assert state.size == model.state.size == 2332800 and np.isfinite(state).all()
    with np.load(checkpoint["path"]) as archive:
        rhs, previous = archive["rhs"], archive["solution"]
    candidate_ref = pilot["methods"][1]["candidate"]
    assert pilot["methods"][1]["degree"] == 4
    assert hashlib.sha256(Path(candidate_ref["path"]).read_bytes()).hexdigest() == candidate_ref["sha256"]
    with np.load(candidate_ref["path"]) as archive:
        previous = archive["solution"]
    mask = np.asarray(model.active_state_mask(inputs))
    native_mapping = model.mapping

    def counted_mapping(x, u):
        result = native_mapping(x, u)
        report["ordinary_maps"] += 1
        return result

    model.mapping = counted_mapping
    report["phase"] = "native_parent_verification"
    save()
    mapped = np.asarray(model.mapping(state, inputs))
    assert np.max(abs(mapped-state-rhs))/np.max(abs(rhs)) < 1e-8
    calls = 0

    def apply_a(vector):
        global calls
        calls += 1
        result = np.asarray(model.product(state, inputs, vector, np.zeros_like(inputs)))
        assert np.isfinite(result).all()
        return result

    original_error = float(np.max(abs(previous-apply_a(previous)-rhs))/np.max(abs(rhs)))
    assert np.isclose(original_error, pilot["methods"][1]["native_residual"], rtol=1e-6, atol=1e-9)
    report["original_native_residual"] = original_error
    report["field_audit"] = []
    report["reused_verified_native_product"] = False
    direction = rhs/np.linalg.norm(rhs)
    product = apply_a(direction)
    for epsilon in (1e-4,1e-5,1e-6,1e-7):
        if sum(all(field["passed"] for field in row["fields"]) for row in report["field_audit"]) >= 2:
            break
        plus = np.asarray(model.mapping(state+epsilon*direction,inputs))
        minus = np.asarray(model.mapping(state-epsilon*direction,inputs))
        secant = (plus-minus)/(2*epsilon)
        row, offset = dict(epsilon=epsilon,fields=[]), 0
        for field in partition["fields"]:
            count = field["coordinates"]
            expected, actual = product[offset:offset+count], secant[offset:offset+count]
            error, norm = float(np.linalg.norm(actual-expected)), float(np.linalg.norm(expected))
            row["fields"].append(dict(field=field["field"], error=error, tangent_norm=norm, passed=bool(np.isfinite(actual).all() and error <= 2e-3*norm+1e-8)))
            offset += count
        assert offset == state.size
        report["field_audit"].append(row)
        save()
    report["native_product_verified"] = sum(all(field["passed"] for field in row["fields"]) for row in report["field_audit"]) >= 2
    report["methods"] = []
    if report["native_product_verified"]:
        for iteration in range(1, 5):
            degree = 4
            report["phase"] = f"degree_{degree}_correction"
            save()
            before, began = calls, time.perf_counter()
            candidate, diagnostics = correction(apply_a,rhs,previous,mask,degree)
            diagnostics.update(iteration=iteration,native_products=calls-before,seconds=time.perf_counter()-began,line_search=[])
            path = directory / f"correction-{iteration}-linear-candidate.npz"
            np.savez_compressed(path,solution=candidate)
            diagnostics["candidate"] = dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            report["methods"].append(diagnostics)
            save()
            if diagnostics["newton_admission"]:
                baseline = float(np.max(abs(rhs)))
                for power in range(16):
                    trial = state+0.5**power*candidate
                    try:
                        residual = float(np.max(abs(trial-np.asarray(model.mapping(trial,inputs)))))
                    except RuntimeError as error:
                        diagnostics["line_search"].append(dict(power=power,error=str(error)))
                        continue
                    diagnostics["line_search"].append(dict(power=power,residual=residual))
                    if residual < (1-1e-4*0.5**power)*baseline:
                        path = directory / f"correction-{iteration}-accepted-state.npz"
                        np.savez_compressed(path,state=trial,inputs=inputs)
                        diagnostics["accepted_state"] = dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                        break
                    save()
            save()
            previous = candidate
            if diagnostics["newton_admission"]:
                break
    assert "veros.core.external.solvers.petsc_jax" not in sys.modules
    report.update(status="measured",phase="complete",native_products=calls)
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
