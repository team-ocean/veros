"""Record the exact convective coefficient activity in failed grid responses."""

import hashlib
import json
import os
from pathlib import Path
import time
import traceback

os.environ.update(
    JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
    XLA_PYTHON_CLIENT_MEM_FRACTION="0.65",
    XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1",
)
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos import fixed_grid
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean

root = Path(__file__).resolve().parent
spec_path = root / "fixed-grid-convection-activity-specification.json"
spec = json.loads(spec_path.read_text())
directory = root / "fixed-grid-convection-activity-gpu"
directory.mkdir(exist_ok=False)
output = directory / "result.json"
started = time.perf_counter()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


parent = json.loads(checked(spec["parent"]).read_text())
assert parent["status"] == "failed"
assert json.loads(checked(spec["verification"]).read_text())["status"] == "passed"
for name, digest in parent["provenance"]["source_sha256"].items():
    assert ref(name)["sha256"] == digest, name
parent_spec = json.loads(checked(parent["specification"]).read_text())
reference = json.loads(checked(parent_spec["reference"]).read_text())
one_day = json.loads(checked(reference["parent"]).read_text())
native = json.loads(checked(one_day["parent"]).read_text())
config = dict(parent["config"], artifact_directory=str(directory))
report = dict(
    status="running", stage="setup", producer=ref(__file__), specification=ref(spec_path),
    parent=spec["parent"], config=config, provenance=collect(config, source_directory=directory / "sources"),
    checks=[], trajectories=[], activity_differences=[], ordinary_calls=0, new_forward_steps=0,
    new_AD_calls=0, ablation_performed=False, physical_change_adopted=False,
    original_grid_admission_passes=False, optimized=False,
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def check(name, condition, detail):
    report["checks"].append(dict(name=name, passed=bool(condition), detail=detail))
    save()
    assert condition, name


def host(value):
    copied = jax.device_put(value, device=jax.devices("gpu")[0], may_alias=False)
    return np.array(np.asarray(copied), copy=True)


def arrays(name, **values):
    path = directory / (name + ".npz")
    assert not path.exists(), path
    np.savez_compressed(path, **values)
    return ref(path)


save()
try:
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    with np.load(checked(native["reference_state"])) as archive:
        base = ocean.prepared.replace_variables(ocean.initial, **{name: jnp.asarray(archive[name]) for name in archive.files})
    fixed_grid.fixed_salinity_conductance(ocean.sim, float(base.variables.dzt[-1]))
    prepared = ocean.sim.prepare_integrator(record_diagnostics=(), checkpoint=True)
    settings = ocean.sim.state.settings
    check("fixed nonprognostic mixing scope", not settings.enable_tke and settings.kappaH_0 == 1e-5, settings.kappaH_0)
    regions = fixed_grid.regional_areas(base.variables, settings, parent_spec["regions_degrees"])
    edges = jnp.asarray(parent_spec["depth_edges_m"])
    observe = jax.jit(lambda carry: fixed_grid.observe(carry, regions, edges))
    move = jax.jit(lambda coordinate: prepared.with_vertical_grid(
        base, widths=fixed_grid.vertical_widths(base.variables.dzt, coordinate)))

    @jax.jit
    def cfl(carry):
        vs = carry.variables
        u = jnp.max(abs(vs.u[2:-2, 2:-2, :, vs.tau]) * vs.maskU[2:-2, 2:-2]
                    / (vs.cost[None, 2:-2, None] * vs.dxt[2:-2, None, None]))
        v = jnp.max(abs(vs.v[2:-2, 2:-2, :, vs.tau]) * vs.maskV[2:-2, 2:-2] / vs.dyt[None, 2:-2, None])
        width = vs.dzt * jnp.where(vs.maskT[2:-2, 2:-2], vs.hfacT[2:-2, 2:-2], 1)
        w = jnp.max(abs(vs.w[2:-2, 2:-2, :, vs.tau]) * vs.maskW[2:-2, 2:-2] / width)
        return jnp.stack((jnp.maximum(u, v), w)) * settings.dt_tracer

    baseline = None
    for coordinate, label in zip(spec["coordinates"], ("baseline", "plus", "minus")):
        report["stage"] = label
        report["ordinary_calls"] += 1
        assert report["ordinary_calls"] <= spec["budget"]["ordinary_calls"]
        carry = move(jnp.asarray(coordinate, dtype=jnp.float64))
        prepared.check_status(carry)
        wet = host(carry.variables.maskW).astype(bool)
        record = dict(Nsqr=[], active_convective_mask=[], output_kappaH=[], pre_step_time=[], pre_step_tau=[])
        max_cfl = np.zeros(2)
        coefficient_matches = []
        for step in range(30):
            vs = carry.variables
            # Neither forcing nor set_eke_diffusivities modifies Nsqr before the TKE call.
            nsqr = host(vs.Nsqr[..., vs.tau])
            mask = (nsqr < 0) & wet
            record["Nsqr"].append(nsqr)
            record["active_convective_mask"].append(mask)
            record["pre_step_time"].append(float(vs.time))
            record["pre_step_tau"].append(int(vs.tau))
            carry, _ = prepared.step(carry)
            prepared.check_status(carry)
            report["new_forward_steps"] += 1
            assert report["new_forward_steps"] <= spec["budget"]["maximum_ordinary_steps"]
            actual = host(carry.variables.kappaH)
            record["output_kappaH"].append(actual)
            expected = np.where(nsqr < 0, 1.0, settings.kappaH_0)
            coefficient_matches.append(bool(np.array_equal(actual, expected)))
            max_cfl = np.maximum(max_cfl, host(cfl(carry)))
            assert np.isfinite(max_cfl).all() and np.max(max_cfl) <= spec["maximum_CFL"]
            if (step + 1) % 10 == 0:
                save()
        profiles = host(observe(carry))
        payload = {key: np.stack(value) for key, value in record.items()}
        payload["wet_maskW"] = wet
        payload["profiles"] = profiles
        row = dict(coordinate=coordinate, label=label, arrays=arrays(label, **payload),
                   profiles=profiles.tolist(), maximum_CFL=max_cfl.tolist(),
                   all_output_coefficients_equal_input_Nsqr_rule=all(coefficient_matches))
        report["trajectories"].append(row)
        save()
        expected = next(item for item in parent["evaluations"] if abs(item["coordinate"] - coordinate) < 1e-14)
        check(label + " bitwise original profile replay", np.array_equal(profiles, np.asarray(expected["profiles"])),
              float(np.max(abs(profiles - expected["profiles"]))))
        check(label + " every exact coefficient replay", all(coefficient_matches), coefficient_matches)
        if baseline is None:
            baseline = payload
            continue
        changed = (payload["active_convective_mask"] != baseline["active_convective_mask"])[:, 2:-2, 2:-2, :-1]
        counts = changed.sum(axis=(1, 2, 3))
        first = None
        if counts.any():
            day = int(np.flatnonzero(counts)[0])
            i, j, k = (int(value) for value in np.argwhere(changed[day])[0])
            i, j = i + 2, j + 2
            index = (day, i, j, k)
            first = dict(step_number=day + 1, input_day=day, halo_inclusive_index=[i, j, k],
                         baseline_Nsqr=float(baseline["Nsqr"][index]), changed_Nsqr=float(payload["Nsqr"][index]),
                         baseline_kappaH=float(baseline["output_kappaH"][index]), changed_kappaH=float(payload["output_kappaH"][index]))
        report["activity_differences"].append(dict(label=label, per_step_changed_internal_interfaces=counts.tolist(),
            changed_interface_steps=int(counts.sum()), first_change=first))
        save()
    report.update(
        status="measured", stage="complete",
        convective_activity_identical=not any(row["changed_interface_steps"] for row in report["activity_differences"]),
        decision="Retain the failed derivative admission. Changed convective activity is a measured candidate mechanism, not a sufficient causal explanation; identical activity excludes mask switching on this tested pair. No ablation, new scales or fit was performed.",
    )
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
finally:
    report["device_memory"] = jax.devices("gpu")[0].memory_stats()
    save()
print(json.dumps(dict(status=report["status"], stage=report["stage"], seconds=report["seconds"])), flush=True)
