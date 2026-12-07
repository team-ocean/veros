import os
os.environ.update(JAX_PLATFORMS="cuda,cpu",XLA_PYTHON_CLIENT_PREALLOCATE="false",JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
"""Continue verified experimental restarts with intermediate derivative gates."""

from pathlib import Path
import hashlib
import json
import sys
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "positive-tke-diffusion-annual-resume/result.json"
annual = json.loads(parent.read_text())
assert annual["status"] == "completed" and annual["measurements"][-1]["step"] == 360
for feature in ("heat", "amoc"):
    assert sum(row["passed"] for row in annual["terminal_products"][feature]["finite_differences"]) >= 2
pilot_path = root / "positive-tke-diffusion-stage/result.json"
pilot = json.loads(pilot_path.read_text())
physics = pilot_path.parent / "physics"
for name, digest in pilot["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
directory = root / "positive-tke-diffusion-long-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
sys.path.insert(0, str(physics))

from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = dict(annual["config"], steps=3600)
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    measurements=[],
    state_snapshots=[],
    restart_snapshots=[],
    adopted=False,
    completed_case=False,
    scope="Positive-updated-TKE diffusion prototype, continuing the complete one-year GPU state and "
    "paired/tangent restarts toward the original ten-year horizon. This is derivative diagnosis, not "
    "a completed perturbation optimization or adopted model change.",
    stopping_rule="At each 120-day boundary stop if fewer than two finite differences match either heat "
    "or overturning at original rtol=2e-3/atol=1e-8. Check native status every day; save current and last passing complete paired/tangent restarts on numerical errors as well as derivative failures, or every complete response year.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(dict(config, spinup_steps=0), CASES["perturbation_trajectory"])
    initial_snapshot = Path(annual["native_prepared_initial_snapshot"]["path"])
    assert (
        hashlib.sha256(initial_snapshot.read_bytes()).hexdigest()
        == annual["native_prepared_initial_snapshot"]["sha256"]
    )
    with np.load(initial_snapshot) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    provider = Response(ocean, (2, 3, 6, 7), dict(config, spinup_steps=0)).finite_provider()
    provider.activate("tangent")
    point = jnp.zeros(4)
    direction = jnp.arange(1, 5, dtype=point.dtype)
    direction /= jnp.linalg.norm(direction)
    template, parameter_template = provider.controls(point, 0, 0)
    _, (tangent_template, parameter_tangent) = jax.jvp(lambda z: provider.controls(z, 0, 0), (point,), (direction,))

    def load(label):
        item = next(row for row in annual["state_snapshots"] if row["step"] == 360 and row["case"] == label)
        path = Path(item["path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
        report["restart_snapshots"].append(item)
        with np.load(path) as archive:
            carry = ocean.prepared.replace_variables(
                template, **{name: jnp.asarray(archive[name]) for name in template.variables.fields()}
            )._replace(
                failure_code=jnp.asarray(archive["failure_code"]),
                failed_iteration=jnp.asarray(archive["failed_iteration"]),
            )
            parameters = {
                name: jnp.asarray(archive["parameter_" + name]) if value is not None else None
                for name, value in parameter_template.items()
            }
            tangent = (
                ocean.prepared.replace_variables(
                    tangent_template,
                    **{
                        name: jnp.asarray(archive["tangent_" + name])
                        for name, value in tangent_template.variables.items()
                        if value.dtype != jax.dtypes.float0
                    },
                )
                if label == "base"
                else None
            )
        ocean.prepared.check_status(carry)
        return carry, parameters, tangent

    base, parameters, tangent = load("base")
    retained_scales=[(index,row["epsilon"]) for index,row in enumerate(annual["terminal_products"]["heat"]["finite_differences"]) if row["epsilon"]<=3e-6]
    epsilons=tuple(epsilon for _,epsilon in retained_scales)
    assert epsilons==(3e-6,1e-6,3e-7)
    report["retained_epsilons"]=list(epsilons)
    report["scale_selection"]="Retain the three finer annual scales, preserving the original two-match criterion. The coarser 1e-5 evidence remains in the parent; this saves two ordinary forward steps per response day."

    pairs = []
    for index, epsilon in retained_scales:
        plus, plus_parameters, _ = load(f"plus-{index}")
        minus, minus_parameters, _ = load(f"minus-{index}")
        pairs.append((epsilon, plus, plus_parameters, minus, minus_parameters))
    value, product = jax.jvp(ocean.observe, (base,), (tangent,))
    last = annual["measurements"][-1]
    for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
        np.testing.assert_allclose(value[index], last[name + "_value"], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(product[index], last[name + "_jvp"], rtol=1e-13, atol=1e-13)
    report["restart_value_and_tangent_verified"] = True
    report["response_settings"] = dict(ocean.sim.state.settings.items())
    assert report["response_settings"] == annual["response_settings"]
    save()


    # Keep one passing boundary in memory; serialize it only if a later gate fails.
    previous_pass = (360, base, parameters, tangent, list(pairs))

    def save_previous_pass():
        day, carry_base, carry_params, carry_tangent, carry_pairs = previous_pass
        report['prior_pass_snapshots']=[]
        states=[('base',carry_base,carry_params,carry_tangent)]
        for index,(_,plus,pp,minus,pm) in enumerate(carry_pairs):
            states.extend(((f'plus-{index}',plus,pp,None),(f'minus-{index}',minus,pm,None)))
        for label,carry,params,derivative in states:
            path=directory/f'prior-pass-{day}-{label}.npz'
            arrays={name:np.asarray(value) for name,value in carry.variables.items()}
            arrays.update(failure_code=np.asarray(carry.failure_code),failed_iteration=np.asarray(carry.failed_iteration))
            arrays.update({'parameter_'+name:np.asarray(value) for name,value in params.items() if value is not None})
            if derivative is not None:
                arrays.update({'tangent_'+name:np.asarray(value) for name,value in derivative.variables.items() if value.dtype!=jax.dtypes.float0})
            np.savez_compressed(path,**arrays)
            report['prior_pass_snapshots'].append(dict(step=day,case=label,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))

    def checkpoint(step):
        states = [("base", base, parameters, tangent)]
        for index, (_, plus, pp, minus, pm) in enumerate(pairs):
            states.extend(((f"plus-{index}", plus, pp, None), (f"minus-{index}", minus, pm, None)))
        for label, carry, params, derivative in states:
            path = directory / f"state-{step}-{label}.npz"
            assert not path.exists()
            arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
            arrays.update(
                failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration)
            )
            arrays.update(
                {"parameter_" + name: np.asarray(value) for name, value in params.items() if value is not None}
            )
            if derivative is not None:
                arrays.update(
                    {
                        "tangent_" + name: np.asarray(value)
                        for name, value in derivative.variables.items()
                        if value.dtype != jax.dtypes.float0
                    }
                )
            np.savez_compressed(path, **arrays)
            report["state_snapshots"].append(
                dict(step=step, case=label, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            )

    for step in range(361, 3601):
        _, tangent = provider.tangent_step(base, parameters, tangent, parameter_tangent)
        base, _ = ocean.prepared.step(base, parameters=parameters)
        updated = []
        for epsilon, plus, pp, minus, pm in pairs:
            plus, _ = ocean.prepared.step(plus, parameters=pp)
            minus, _ = ocean.prepared.step(minus, parameters=pm)
            updated.append((epsilon, plus, pp, minus, pm))
        pairs = updated
        carries = [base] + [carry for _, plus, _, minus, _ in pairs for carry in (plus, minus)]
        failure_codes = np.asarray(jnp.stack([carry.failure_code for carry in carries]))
        if np.any(failure_codes):
            report['native_failure_step'] = step
            report['native_failure_codes'] = failure_codes.tolist()
            checkpoint(step)
            save()
            ocean.prepared.check_status(carries[int(np.flatnonzero(failure_codes)[0])])
        if step % 120:
            continue
        value, product = jax.jvp(ocean.observe, (base,), (tangent,))
        row = dict(step=step, finite_differences=[])
        for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
            row[name + "_value"] = float(value[index])
            row[name + "_jvp"] = float(product[index])
        for epsilon, plus, pp, minus, pm in pairs:
            for carry in (base, plus, minus):
                ocean.prepared.check_status(carry)
            plus_value, minus_value = ocean.observe(plus), ocean.observe(minus)
            fd = (plus_value - minus_value) / (2 * epsilon)
            sample = dict(epsilon=epsilon)
            for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
                sample[name] = float(fd[index])
                sample[name + "_plus"] = float(plus_value[index])
                sample[name + "_minus"] = float(minus_value[index])
                sample[name + "_passed"] = bool(np.isclose(fd[index], product[index], rtol=2e-3, atol=1e-8))

            sample['fields']={}
            for field,mask_name in [('temp','maskT'),('salt','maskT'),('tke','maskW'),('eke','maskW')]:
                wet=np.asarray(getattr(base.variables,mask_name)[2:-2,2:-2])>0
                ad=np.asarray(getattr(tangent.variables,field)[2:-2,2:-2,:,base.variables.tau])
                fd=np.asarray((getattr(plus.variables,field)[2:-2,2:-2,:,plus.variables.tau]-getattr(minus.variables,field)[2:-2,2:-2,:,minus.variables.tau])/(2*epsilon))
                delta=fd-ad
                location=np.unravel_index(np.argmax(abs(delta)*wet),delta.shape)
                sample['fields'][field]=dict(tangent_norm=float(np.linalg.norm(ad[wet])),secant_norm=float(np.linalg.norm(fd[wet])),
                    relative_error=float(np.linalg.norm(delta[wet])/max(np.linalg.norm(ad[wet]),1e-30)),worst_interior_index=list(map(int,location)))
            row["finite_differences"].append(sample)
        row["matches"] = {
            name: sum(sample[name + "_passed"] for sample in row["finite_differences"]) for name in ("heat", "amoc")
        }
        row["elapsed_seconds"]=time.perf_counter()-started
        report["measurements"].append(row)
        save()
        print(json.dumps(dict(step=step, matches=row["matches"])), flush=True)
        failed = min(row["matches"].values()) < 2
        if failed or step % 360 == 0:
            checkpoint(step)
            save()
        if failed:
            save_previous_pass()
            report.update(status="stopped_derivative_gate", stop_day=step)
            break
        previous_pass=(step,base,parameters,tangent,list(pairs))
    else:
        report["status"] = "completed"
    save()
except Exception:
    error = traceback.format_exc()
    try:
        if 'previous_pass' in locals():
            save_previous_pass()
        if 'step' in locals() and not any(row['step'] == step for row in report['state_snapshots']):
            checkpoint(step)
    except Exception:
        report['failure_checkpoint_error'] = traceback.format_exc()
    report.update(status='error', error=error)
    save()
    raise
