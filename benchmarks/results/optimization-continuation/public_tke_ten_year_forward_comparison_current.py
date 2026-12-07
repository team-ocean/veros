"""Compare current default and optional TKE physics over a matched ten-year window."""

from pathlib import Path
import ast
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
paths = [
    root / name
    for name in (
        "public-tke-terminal-objective/result.json",
        "public-tke-annual-parity/result.json",
        "positive-tke-stock-budget-verification.json",
        "terminal-feature-schedule-source-compatibility.json",
    )
]
candidate, annual, budget_proof, compatibility = [json.loads(path.read_text()) for path in paths]
assert candidate["status"] == annual["status"] == budget_proof["status"] == "passed"
for name, digest in candidate["provenance"]["source_sha256"].items():
    if name.startswith("veros/") or name in ("benchmarks/ad_demos/research_ocean.py",):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
assert compatibility["status"] == "passed"
assert compatibility["parents"][0]["sha256"] == hashlib.sha256(paths[0].read_bytes()).hexdigest()
for group in ("unchanged_numerical_sources", "current_adapter_source_sha256"):
    for name, digest in compatibility[group].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
directory = root / "public-tke-ten-year-forward-comparison-current"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
os.environ.update(
    JAX_PLATFORMS="cuda,cpu",
    XLA_PYTHON_CLIENT_PREALLOCATE="false",
    JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu",
)
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = dict(candidate["config"], tke_policy="default")
record = next(row for row in annual["cases"] if row["config"]["tke_policy"] == "default")["preparation"]["reference"]
assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
budget_source = budget_proof["producer"]
assert hashlib.sha256(Path(budget_source["path"]).read_bytes()).hexdigest() == budget_source["sha256"]
function = next(
    node
    for node in ast.parse(Path(budget_source["path"]).read_bytes()).body
    if isinstance(node, ast.FunctionDef) and node.name == "budgets"
)
namespace = dict(np=np)
exec(compile(ast.Module(body=[function], type_ignores=[]), budget_source["path"], "exec"), namespace)
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    provenance=collect(config, source_directory=directory / "sources"),
    initial_snapshot=record,
    budget_function_source=budget_source,
    comparisons=[],
    checks=[],
    adopted=False,
    completed_case=False,
    scope="One ordinary current-source default-policy trajectory compared with retained current-source "
    "positive-diffusion states. Both use independently reproduced 360-day policy-specific preparations, "
    "the same zero controls, GPU, native timesteps and 3600-day response. Native settings differ "
    "only in enable_tke_positive_diffusion. Measure fields, circulation and turbulence budgets; "
    "retain energy-sign limitations. No derivative repeat, empirical tolerance for climate "
    "equivalence, total-ocean-energy claim or policy adoption follows from this comparison.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    settings = dict(ocean.sim.state.settings.items())
    changed = [name for name in settings if settings[name] != candidate["response_settings"][name]]
    assert changed == ["enable_tke_positive_diffusion"], changed
    report["response_settings"] = settings
    with np.load(record["path"]) as data:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(data[name]) for name in ocean.initial.variables.fields()}
        )
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    provider.activate("forward")
    carry, parameters = provider.controls(jnp.zeros(4, dtype=jnp.float64), 0, 0)
    for step in range(1, 3601):
        carry, _ = ocean.prepared.step(carry, parameters=parameters)
        ocean.prepared.check_status(carry)
        if step % 360 == 0:
            report["forward_step"] = step
            save()
            print(json.dumps(dict(step=step)), flush=True)
        if step not in (1200, 2400, 3600):
            continue
        reference = next(ref for ref in candidate["state_snapshots"] if ref["label"] == f"state-{step}-base")
        assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
        with np.load(reference["path"]) as data:
            proposed = {name: data[name] for name in data.files}
        production = {name: np.asarray(value) for name, value in carry.variables.items()}
        production.update(
            failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration)
        )
        production.update(
            {"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None}
        )
        for name in (
            "area_t",
            "area_u",
            "area_v",
            "dzt",
            "dzw",
            "maskT",
            "maskU",
            "maskV",
            "maskW",
            "kbot",
            "time",
            "itt",
        ):
            np.testing.assert_array_equal(production[name], proposed[name])
        for name in production:
            if name.startswith(("research_", "parameter_")):
                np.testing.assert_array_equal(production[name], proposed[name])
        path = directory / f"default-{step}.npz"
        np.savez_compressed(path, **production)
        row = dict(
            step=step,
            production_state=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
            candidate_state=reference,
            fields={},
            circulation={},
            budgets={},
        )
        for name in ("temp", "salt", "u", "v", "tke", "eke"):
            before = production[name][2:-2, 2:-2, :, int(production["tau"])]
            after = proposed[name][2:-2, 2:-2, :, int(proposed["tau"])]
            if name in ("tke", "eke"):
                width = production["dzw"].copy()
                width[-1] *= 0.5
                weights = production["area_t"][2:-2, 2:-2, None] * width * production["maskW"][2:-2, 2:-2]
            else:
                suffix = "u" if name == "u" else "v" if name == "v" else "t"
                weights = (
                    production["area_" + suffix][2:-2, 2:-2, None]
                    * production["dzt"]
                    * production["mask" + suffix.upper()][2:-2, 2:-2]
                )
            row["fields"][name] = dict(
                weighted_rms_difference=float(np.sqrt(np.sum(weights * (after - before) ** 2) / weights.sum())),
                maximum_wet_difference=float(np.max(abs(after - before)[weights > 0])),
            )
            if name in ("tke", "eke"):
                row["fields"][name]["states"] = {
                    label: dict(
                        minimum=float(value[weights > 0].min()),
                        negative_volume_fraction=float(np.sum(weights * (value < 0)) / weights.sum()),
                    )
                    for label, value in (("default", before), ("positive_diffusion", after))
                }
        observed = ocean.observe(carry)
        old = next(item for item in candidate["measurements"] if item["step"] == step)
        for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
            before, after = float(observed[index]), old[name + "_value"]
            row["circulation"][name] = dict(
                default=before, positive_diffusion=after, relative_difference=(after - before) / before
            )
        row["budgets"] = {
            label: namespace["budgets"](state, settings)
            for label, state in (("default", production), ("positive_diffusion", proposed))
        }
        report["checks"].append(dict(name="matched geometry, forcing and time", step=step, passed=True))
        report["checks"].append(
            dict(
                name="both turbulence budgets",
                step=step,
                passed=all(item["passed"] for pair in row["budgets"].values() for item in pair.values()),
            )
        )
        report["comparisons"].append(row)
        save()
    report.update(status="measured", all_sampled_budgets_pass=all(item["passed"] for item in report["checks"]))
    save()
    assert report["all_sampled_budgets_pass"]
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
