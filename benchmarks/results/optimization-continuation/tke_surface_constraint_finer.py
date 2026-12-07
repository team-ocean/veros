"""Check a narrower day-1080 neighborhood without another AD trajectory."""

from pathlib import Path
import hashlib
import json
import sys
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "tke-surface-constraint-long/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "stopped_derivative_gate" and prior["stop_day"] == 1080
last = prior["measurements"][-1]
assert last["matches"] == dict(heat=0, amoc=0)
pilot_path = root / "tke-surface-constraint-pilot/result.json"
pilot = json.loads(pilot_path.read_text())
physics = pilot_path.parent / "physics"
for name, digest in pilot["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
directory = root / "tke-surface-constraint-finer"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
sys.path.insert(0, str(physics))

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = dict(prior["config"], steps=1080, spinup_steps=0)
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    new_ad_trajectories=0,
    samples=[],
    progress=[],
    adopted=False,
    completed_case=False,
    stopping_rule="Evaluate epsilon 1e-7. Continue to 3e-8 only if both scalar derivatives match retained "
    "AD at rtol=2e-3/atol=1e-8. Two matches permit further investigation, not case acceptance.",
    scope="Forward-only diagnostic on the exact stopped experimental CPU operator and historical initial "
    "carry. Preserve the failed larger scales and the original ten-year case gate.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    annual = json.loads(Path(prior["parent"]["path"]).read_text())
    initial = annual["native_prepared_initial_snapshot"]
    assert hashlib.sha256(Path(initial["path"]).read_bytes()).hexdigest() == initial["sha256"]
    with np.load(initial["path"]) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    assert dict(ocean.sim.state.settings.items()) == prior["response_settings"]
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    provider.activate("forward")
    point = jnp.zeros(4)
    direction = jnp.arange(1, 5, dtype=point.dtype)
    direction /= jnp.linalg.norm(direction)
    for epsilon in (1e-7, 3e-8):
        positive, pp = provider.controls(point + epsilon * direction, 0, 0)
        negative, pm = provider.controls(point - epsilon * direction, 0, 0)
        for step in range(1, 1081):
            positive, _ = ocean.prepared.step(positive, parameters=pp)
            negative, _ = ocean.prepared.step(negative, parameters=pm)
            if step % 120 == 0:
                ocean.prepared.check_status(positive)
                ocean.prepared.check_status(negative)
                report["progress"].append(dict(epsilon=epsilon, step=step))
                save()
        plus, minus = ocean.observe(positive), ocean.observe(negative)
        difference = (plus - minus) / (2 * epsilon)
        sample = dict(epsilon=epsilon, products={})
        for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
            ad = last[name + "_jvp"]
            sample["products"][name] = dict(
                ad=ad,
                difference=float(difference[index]),
                plus=float(plus[index]),
                minus=float(minus[index]),
                passed=bool(np.isclose(difference[index], ad, rtol=2e-3, atol=1e-8)),
            )
        report["samples"].append(sample)
        save()
        if not all(row["passed"] for row in sample["products"].values()):
            break
    report.update(
        status="measured",
        resolved_narrow_neighborhood=len(report["samples"]) == 2
        and all(row["passed"] for sample in report["samples"] for row in sample["products"].values()),
    )
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
