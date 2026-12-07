import os
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
"""Bracket the localized interior-column failure from a verified saved restart."""

from pathlib import Path
import hashlib
import json
import sys
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "consistent-tke-pressure-fixed-long-gpu/result.json"
annual = json.loads(parent.read_text())
assert annual["status"] == "stopped_derivative_gate" and annual["stop_day"] == 960
pilot_path = root / "pressure-failure-step-replay/result.json"
pilot = json.loads(pilot_path.read_text())
physics = pilot_path.parent / "physics"
for name, digest in pilot["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
directory = root / "consistent-tke-pressure-fixed-column-growth"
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
config = dict(annual["config"], steps=960, spinup_steps=0)
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    restart_snapshots=[],
    snapshots=[],
    measurements=[],
    interior_column=[72, 12],
    epsilon=1e-6,
    adopted=False,
    completed_case=False,
    stopping_rule="From day 840 stop at the first target-column temperature tangent norm above 0.1 "
    "with relative secant error above 0.01, or day 960. These are localization triggers, not case gates.",
    scope="Frozen coupled-TKE prototype with corrected pressure fallback, exact last-passing day-840 restart and smallest "
    "saved paired control scale. Save the triggering transition and attribute incoming error before "
    "considering another model variant.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    provider.activate("tangent")
    point = jnp.zeros(4)
    direction = jnp.arange(1, 5, dtype=point.dtype)
    direction /= jnp.linalg.norm(direction)
    template, parameter_template = provider.controls(point, 0, 0)
    _, (tangent_template, parameter_tangent) = jax.jvp(lambda z: provider.controls(z, 0, 0), (point,), (direction,))

    def load(label):
        item = next(row for row in annual["prior_pass_snapshots"] if row["step"] == 840 and row["case"] == label)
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
        return carry, parameters, tangent

    base, parameters, tangent = load("base")
    positive, pp, _ = load("plus-2")
    negative, pm, _ = load("minus-2")
    assert dict(ocean.sim.state.settings.items()) == annual["response_settings"]
    value, product = jax.jvp(ocean.observe, (base,), (tangent,))
    for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
        np.testing.assert_allclose(value[index], next(row for row in annual["measurements"] if row["step"] == 840)[name + "_value"], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(product[index], next(row for row in annual["measurements"] if row["step"] == 840)[name + "_jvp"], rtol=1e-13, atol=1e-13)
    report["restart_value_and_tangent_verified"] = True
    i, j = 74, 14
    epsilon = 1e-6

    def fields(carry, derivative, plus, minus):
        rows = {}
        for name in ("temp", "salt", "tke", "eke"):
            ad = np.asarray(getattr(derivative.variables, name)[i, j, :, carry.variables.tau])
            fd = np.asarray(
                (
                    getattr(plus.variables, name)[i, j, :, plus.variables.tau]
                    - getattr(minus.variables, name)[i, j, :, minus.variables.tau]
                )
                / (2 * epsilon)
            )
            rows[name] = dict(
                tangent_norm=float(np.linalg.norm(ad)),
                secant_norm=float(np.linalg.norm(fd)),
                error_norm=float(np.linalg.norm(fd - ad)),
                relative_error=float(np.linalg.norm(fd - ad) / max(np.linalg.norm(ad), 1e-30)),
            )
        return rows

    report["restart_column_fields"] = fields(base, tangent, positive, negative)
    save()

    def snapshot(day, label, carry, params, derivative=None):
        path = directory / f"state-{day}-{label}.npz"
        arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update({"parameter_" + name: np.asarray(value) for name, value in params.items() if value is not None})
        if derivative is not None:
            arrays.update(
                {
                    "tangent_" + name: np.asarray(value)
                    for name, value in derivative.variables.items()
                    if value.dtype != jax.dtypes.float0
                }
            )
        np.savez_compressed(path, **arrays)
        report["snapshots"].append(
            dict(day=day, case=label, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        )

    for step in range(841, 961):
        _, next_tangent = provider.tangent_step(base, parameters, tangent, parameter_tangent)
        next_base, _ = ocean.prepared.step(base, parameters=parameters)
        next_positive, _ = ocean.prepared.step(positive, parameters=pp)
        next_negative, _ = ocean.prepared.step(negative, parameters=pm)
        for carry in (next_base, next_positive, next_negative):
            ocean.prepared.check_status(carry)
        row = dict(step=step, fields=fields(next_base, next_tangent, next_positive, next_negative))
        report["measurements"].append(row)
        if step % 30 == 0:
            save()
        trigger = row["fields"]["temp"]["tangent_norm"] > 0.1 and row["fields"]["temp"]["relative_error"] > 0.01
        if trigger or step == 960:
            report["trigger_day"] = step
            report["trigger_condition_met"] = trigger
            for day, label, carry, params, derivative in (
                (step - 1, "base", base, parameters, tangent),
                (step, "base", next_base, parameters, next_tangent),
                (step - 1, "plus", positive, pp, None),
                (step, "plus", next_positive, pp, None),
                (step - 1, "minus", negative, pm, None),
                (step, "minus", next_negative, pm, None),
            ):
                snapshot(day, label, carry, params, derivative)
            errors = {
                name: (getattr(positive.variables, name) - getattr(negative.variables, name)) / (2 * epsilon) - value
                for name, value in tangent.variables.items()
                if value.dtype != jax.dtypes.float0
            }
            report["incoming_groups"] = []
            for group, names in (
                ("all", set(errors)),
                ("tke", {"tke"}),
                ("eke", {"eke"}),
                ("tracers", {"temp", "salt"}),
                ("other", set(errors) - {"tke", "eke", "temp", "salt"}),
            ):
                seed = ocean.prepared.replace_variables(
                    tangent_template,
                    **{name: value if name in names else jnp.zeros_like(value) for name, value in errors.items()},
                )
                _, transported = provider.tangent_step(
                    base, parameters, seed, {name: jnp.zeros_like(value) for name, value in parameters.items()}
                )
                entry = dict(group=group, fields={})
                for name in ("temp", "salt", "tke", "eke"):
                    column = np.asarray(getattr(transported.variables, name)[i, j, :, next_base.variables.tau])
                    entry["fields"][name] = dict(norm=float(np.linalg.norm(column)), values=column.tolist())
                report["incoming_groups"].append(entry)
                save()
            report["status"] = "measured"
            save()
            break
        base, tangent, positive, negative = next_base, next_tangent, next_positive, next_negative
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
