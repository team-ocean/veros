"""Bounded four-hour passage derivatives and matched physical refinements."""

import gc
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.65",
                  XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos import passage_response
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from veros.checkpointing import BinomialSchedule, CheckpointedIntegrator

root = Path(__file__).resolve().parent
spec_path = root / "passage-pressure-study-v3-specification.json"
spec = json.loads(spec_path.read_text())
directory = root / "passage-pressure-study-v3-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
device = jax.devices("gpu")[0]


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


report = dict(status="running", stage="setup", producer=ref(__file__), specification=ref(spec_path),
              provenance=collect(dict(setup="passage_pressure_v3"), source_directory=directory / "sources"),
              checks=[], runs=[], memory=[], ordinary_steps=0, tangent_steps=0,
              completed_matrix_case=False, optimized=False, reverse_compiler_options=None)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def check(name, passed, detail, *, prerequisite=True):
    report["checks"].append(dict(name=name, passed=bool(passed), detail=detail, prerequisite=prerequisite))
    save()
    if prerequisite:
        assert passed, name


def snapshot(name, carry):
    path = directory / (name + ".npz")
    assert not path.exists()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for key, value in carry.variables.items():
            if value.dtype == jax.dtypes.float0:
                continue
            # Avoid retaining host mirrors on live device arrays.
            value = np.asarray(jax.device_put(value, device=device, may_alias=False))
            with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, value, allow_pickle=False)
    return ref(path)


def memory(stage):
    statistics = device.memory_stats()
    report["memory"].append(dict(stage=stage, device=statistics))
    save()
    assert statistics["peak_bytes_in_use"] <= spec["budget"]["maximum_active_GPU_bytes"]


def instruments(model):
    dt = model.state.settings.dt_tracer
    r = model.state.settings.nx // 12
    observe = jax.jit(lambda carry: passage_response.diagnostics(carry.variables, refinement=r, dt_seconds=dt))

    def metrics(carry):
        vs = carry.variables
        wet = vs.maskT[2:-2, 2:-2]
        volume = vs.area_t[2:-2, 2:-2, None] * vs.dzt * vs.hfacT[2:-2, 2:-2]
        inv = jnp.stack([jnp.sum(getattr(vs, name)[2:-2, 2:-2, :, vs.tau] * volume)
                         for name in ("temp", "salt")])
        u = jnp.max(abs(vs.u[2:-2, 2:-2, :, vs.tau]) * vs.maskU[2:-2, 2:-2] / vs.dxt[2:-2, None, None])
        v = jnp.max(abs(vs.v[2:-2, 2:-2, :, vs.tau]) * vs.maskV[2:-2, 2:-2] / vs.dyt[None, 2:-2, None])
        dz = vs.dzt * jnp.where(wet, vs.hfacT[2:-2, 2:-2], 1)
        w = jnp.max(abs(vs.w[2:-2, 2:-2, :, vs.tau]) * vs.maskW[2:-2, 2:-2] / dz)
        speed = jnp.max(jnp.stack([jnp.max(abs(getattr(vs, name))) for name in ("u", "v", "w")]))
        return jnp.concatenate((inv, jnp.stack((jnp.maximum(u, v) * dt, w * dt, speed))))

    metrics = jax.jit(metrics)

    def monitor(prepared, carry, initial_inventory):
        prepared.check_status(carry)
        numbers = np.asarray(metrics(carry))
        flow = np.asarray(observe(carry))
        if int(carry.variables.itt) == 1:
            previous = model.state.variables.psi[..., model.state.variables.tau]
            flow = np.asarray(passage_response.diagnostics(carry.variables, refinement=r,
                              dt_seconds=dt, previous_pressure=previous))
        drift = abs((numbers[:2] - initial_inventory) / initial_inventory)
        balance = abs(flow[2] + flow[4])
        assert np.isfinite(numbers).all() and np.isfinite(flow).all()
        assert np.max(numbers[2:4]) <= spec["maximum_CFL"], numbers
        assert np.max(drift) <= spec["inventory_relative_tolerance"], drift
        assert balance <= 1e-5 * max(flow[0], flow[1], abs(flow[4]), 1e-6), (flow, balance)
        return dict(flow_sv=flow.tolist(), CFL=numbers[2:4].tolist(),
                    maximum_speed_m_s=float(numbers[4]), relative_inventory_drift=drift.tolist(),
                    storage_balance_residual_sv=float(balance))

    return observe, metrics, monitor


def ordinary(model, prepared, carry, *, label, depth=175., refinement=1):
    observe, metrics, monitor = instruments(model)
    steps = round(4 * 3600 / model.state.settings.dt_tracer)
    row = dict(label=label, depth_m=depth, refinement=refinement, dt_seconds=model.state.settings.dt_tracer,
               settings=dict(model.state.settings.items()), initial=snapshot(label + "-initial", carry),
               initial_inventory=np.asarray(metrics(carry))[:2].tolist(), samples=[])
    report["runs"].append(row)
    save()
    for index in range(steps):
        carry, _ = prepared.step(carry)
        report["ordinary_steps"] += 1
        assert report["ordinary_steps"] <= spec["budget"]["maximum_ordinary_steps"]
        sample = monitor(prepared, carry, np.asarray(row["initial_inventory"]))
        sample["step"] = index + 1
        row["samples"].append(sample)
        if (index + 1) % 12 == 0:
            save()
    row.update(endpoint=snapshot(label + "-endpoint", carry), flow_sv=np.asarray(observe(carry)).tolist())
    save()
    memory(label)
    return carry, np.asarray(row["flow_sv"])


save()
try:
    from passage_pressure_override import install
    report['experimental_pressure'] = install(directory)
    model = passage_response.simulation(contrast_k=0)
    with model.state.settings.unlock():
        model.state.settings.kappaH_0 = 0
    prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
    initial = prepared.pack(model.state)
    _, resting = ordinary(model, prepared, initial, label='stratified-zero-mixing-rest')
    rest_row = report['runs'][-1]
    check('stratified four-hour rest with physical partial-cell averages',
          max(row['maximum_speed_m_s'] for row in rest_row['samples']) <= 1e-12,
          rest_row['flow_sv'])
    del model, prepared, initial
    jax.clear_caches()
    gc.collect()
    model = passage_response.simulation()
    prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
    original = prepared.pack(model.state)
    control = jax.jit(lambda carry, depth: passage_response.controlled(prepared, carry, depth))
    move = lambda depth: control(original, depth)
    observe, metrics, monitor = instruments(model)
    report["stage"] = "coarse_native_products"
    initial, direction = jax.jvp(move, (jnp.asarray(175.),), (jnp.asarray(1.),))
    carry = initial
    inventory = np.asarray(metrics(initial))[:2]
    tangent_step = jax.jit(lambda c, dc: jax.jvp(lambda state: prepared.step(state)[0], (c,), (dc,)))
    for index in range(48):
        _, direction = tangent_step(carry, direction)
        carry, _ = prepared.step(carry)
        report["tangent_steps"] += 1
        monitor(prepared, carry, inventory)
        if (index + 1) % 12 == 0:
            save()
    values, tangent = jax.jvp(observe, (carry,), (direction,))
    report["tangent"] = dict(value_sv=np.asarray(values).tolist(), derivative_sv_per_m=np.asarray(tangent).tolist(),
                             endpoint=snapshot("tangent", carry))
    save()
    driver = CheckpointedIntegrator(prepared, terminal_objective=lambda state: observe(state)[3])
    result = driver.value_and_grad(initial, n_steps=48, schedule=BinomialSchedule(48, ram_checkpoints=16),
                                   checkpoint_device=device,
                                   observer=lambda index, state: monitor(prepared, state, inventory))
    _, pullback = jax.vjp(move, jnp.asarray(175.))
    gradient = float(pullback(result.gradient)[0])
    replay = []
    for name, value in carry.variables.items():
        equal = np.array_equal(np.asarray(jax.device_put(value, device=device, may_alias=False)),
                               np.asarray(jax.device_put(getattr(result.final.variables, name), device=device, may_alias=False)))
        replay.append(dict(field=name, bitwise=equal))
    finite = {name: bool(jnp.all(jnp.isfinite(value))) for name, value in result.gradient.variables.items()
              if jnp.issubdtype(value.dtype, jnp.floating)}
    report["adjoint"] = dict(value_sv=float(result.value), derivative_sv_per_m=gradient,
                             statistics=result.statistics, replay=replay, finite_gradient_fields=finite,
                             endpoint=snapshot("checkpoint", result.final), gradient=snapshot("carry-gradient", result.gradient))
    memory("checkpoint")
    check("coarse full native transpose", np.isclose(gradient, tangent[3], rtol=1e-5, atol=1e-9), gradient)
    check("coarse bitwise native replay", all(item["bitwise"] for item in replay), replay)
    check("coarse finite full carry gradient", all(finite.values()), finite)
    del result, driver, direction, tangent_step, pullback
    jax.clear_caches()
    gc.collect()
    report["stage"] = "ordinary_derivative_and_finite_gates"
    baseline, flow = ordinary(model, prepared, move(jnp.asarray(175.)), label="coarse-baseline")
    check("ordinary and differentiated observables", np.allclose(flow, values, rtol=1e-10, atol=1e-9), flow.tolist())
    fd = []
    for epsilon in spec["FD_scales_m"]:
        _, plus = ordinary(model, prepared, move(jnp.asarray(175. + epsilon)), label=f"FD-{epsilon}-plus", depth=175. + epsilon)
        _, minus = ordinary(model, prepared, move(jnp.asarray(175. - epsilon)), label=f"FD-{epsilon}-minus", depth=175. - epsilon)
        difference = (plus - minus) / (2 * epsilon)
        passed = np.isclose(difference, tangent, rtol=2e-3, atol=1e-9)
        fd.append(dict(epsilon_m=epsilon, derivative_sv_per_m=difference.tolist(), passed=passed.tolist()))
        report["FD"] = fd
        save()
    check("all five diagnostics at every finite-difference scale", all(all(row["passed"]) for row in fd), fd)
    finite_changes = []
    for depth in spec["useful_depths_m"]:
        _, changed = ordinary(model, prepared, move(jnp.asarray(depth)), label=f"finite-{depth}", depth=depth)
        predicted = flow[3] + float(tangent[3]) * (depth - 175.)
        error = abs(changed[3] - predicted)
        passes = error <= .20 * abs(changed[3] - flow[3]) + 1e-6
        finite_changes.append(dict(depth_m=depth, paired_exchange_sv=float(changed[3]), predicted_sv=predicted,
                                   linear_error_sv=error, twenty_percent_change_gate=bool(passes)))
    report["finite_changes"] = finite_changes
    check("useful finite paired-exchange predictions", all(row["twenty_percent_change_gate"] for row in finite_changes),
          finite_changes, prerequisite=False)
    rest_initial = jax.jit(lambda state: passage_response.controlled(prepared, state, jnp.asarray(175.),
                              contrast_k=0., vertical_gradient=0.))(original)
    _, resting = ordinary(model, prepared, rest_initial, label="uniform-rest")
    rest_row = report["runs"][-1]
    check("uniform four-hour rest", max(row["maximum_speed_m_s"] for row in rest_row["samples"]) <= 1e-12,
          rest_row["flow_sv"])
    del model, prepared, original, control, move, observe, metrics, monitor, initial, carry, baseline, rest_initial
    jax.clear_caches()
    gc.collect()
    report["stage"] = "matched_refinement"
    refined = {}
    for spatial, temporal, label in ((1, 2, "coarse-half-dt"), (2, 2, "refined-2"), (4, 4, "refined-4")):
        model = passage_response.simulation(refinement=spatial, time_refinement=temporal)
        prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
        _, value = ordinary(model, prepared, prepared.pack(model.state), label=label, refinement=spatial)
        refined[label] = value
        del model, prepared
        jax.clear_caches()
        gc.collect()
    comparisons = []
    for name, left, right, threshold in (("time refinement", flow, refined["coarse-half-dt"], .05),
             ("fine spatial refinement", refined["refined-2"], refined["refined-4"], .10),
             ("coarse to fine realization", flow, refined["refined-4"], .10)):
        errors = abs((left[[0, 1, 3]] - right[[0, 1, 3]]) / right[[0, 1, 3]])
        comparisons.append(dict(name=name, relative_errors=errors.tolist(), threshold=threshold))
        check(name, np.all(errors <= threshold), comparisons[-1], prerequisite=False)
    report.update(status="measured", stage="complete", refinement_comparisons=comparisons,
                  decision="Assess the recorded derivative, useful finite response and refinement gates separately. No optimizer or original matrix promotion.",
                  scope="Separate V3 four-hour unforced linear-EOS fixed-basin initial-value problems with shared-face pressure quadrature and matched physical tracer averages. Energy conservation is disabled; no compatibility with the established pressure/enthalpy work identity is claimed. Depth changes add their declared initial water inventory; no excavation-event redistribution, sustained exchange or annual design is established.")
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(),
                  decision="Stop at the failed prerequisite without optimization, changed tolerances or an unchanged rerun.")
finally:
    save()
print(json.dumps(dict(status=report["status"], stage=report["stage"], seconds=report["seconds"])), flush=True)
