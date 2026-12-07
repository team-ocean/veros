"""Test one smaller scale after independent tangent and adjoint agreement."""

from pathlib import Path
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
paths = [
    (root / (name + ".json")) if name == "constraint-cost-start-snapshot" else root / name / "result.json"
    for name in (
        "public-tke-terminal-objective",
        "constraint-cost-start-snapshot",
    )
]
zero, parent = [json.loads(path.read_text()) for path in paths]
assert parent["status"] == "running" and parent["gradients"][2]["status"] == "completed"
for name, digest in parent["provenance"]["source_sha256"].items():
    if (name.startswith("veros/") and name != "veros/adjustment.py") or name.startswith("benchmarks/ad_demos/") and not name.endswith("/triage.py"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
import ast
import zipfile
with zipfile.ZipFile(parent["provenance"]["source_snapshot"]) as archive:
    previous = ast.parse(archive.read("veros/adjustment.py"))
current = ast.parse(Path("veros/adjustment.py").read_text())
for module in (previous, current):
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "ImplicitResponse")
    cls.body = [node for node in cls.body if not isinstance(node, ast.FunctionDef) or node.name != "stability"]
assert ast.dump(previous, include_attributes=False) == ast.dump(current, include_attributes=False)
prior_path = root / "public-tke-constraint-cost-start-bracket/result.json"
prior = json.loads(prior_path.read_text())
assert prior["status"] == "stopped_derivative_gate" and prior["taylor_passed"]
assert sum(sample["passed"] for sample in prior["samples"]) == 1
paths.append(prior_path)
tangent_path = root / "public-tke-constraint-cost-start-tangent/result.json"
tangent_report = json.loads(tangent_path.read_text())
assert tangent_report["status"] == "passed" and all(row["passed"] for row in tangent_report["checks"])
paths.append(tangent_path)
directory = root / "public-tke-constraint-cost-start-last-scale"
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
config = zero["config"]
selected = parent["gradients"][2]
point = jnp.asarray(selected["controls"])
gradient = jnp.asarray(selected["gradient"])
direction = jnp.arange(1, 5, dtype=point.dtype)
direction /= jnp.linalg.norm(direction)
assert np.linalg.norm(point) < 1
value = selected["value"]
derivative = float(jnp.vdot(gradient, direction))
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    provenance=collect(config, source_directory=directory / "sources"),
    point=point.tolist(),
    gradient=gradient.tolist(),
    direction=direction.tolist(),
    value=value,
    derivative=derivative,
    samples=list(prior["samples"]),
    snapshots=list(prior["snapshots"]),
    checks=[],
    new_ad_products=0,
    scope="Forward-only derivative conditioning check at the exact first cost-stage control, using "
    "its saved complete terminal AMOC adjoint. Use the original normalized coordinate direction, "
    "finite-difference and Taylor tolerances. Reuse all seven retained pairs and the independent tangent verification; add only 1e-9 below the passing 3e-9 scale, preserving "
    "observed failures. No AD trajectory or optimizer iteration is repeated. The source difference "
    "is confined to the unused adjusted-stability diagnostic; finite physics matches exactly.",
    completed_case=False,
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def resolved():
    rows = report["samples"]
    orders = [
        float(np.log(a["remainder"] / b["remainder"]) / np.log(a["epsilon"] / b["epsilon"]))
        for a, b in zip(rows[:-1], rows[1:])
        if a["remainder"] > 1e-13 and b["remainder"] > 1e-13
    ]
    plateau = sum(row["passed"] for row in rows) >= 2
    taylor = bool(rows) and (
        any(1.7 < order < 2.3 for order in orders) or max(row["remainder"] for row in rows) <= 1e-9 * max(1, abs(value))
    )
    report.update(plateau_passed=plateau, taylor_passed=taylor, taylor_orders=orders)
    return plateau and taylor


save()
try:
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    reference = zero["initial_snapshot"]
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
    with np.load(reference["path"]) as data:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(data[name]) for name in ocean.initial.variables.fields()}
        )
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    provider.activate("forward")
    target = parent["target_overturning_sv"]
    assert report["point"] == prior["point"] and report["gradient"] == prior["gradient"]
    assert derivative == prior["derivative"]
    assert point.tolist() == tangent_report["point"] and direction.tolist() == tangent_report["direction"]
    for epsilons in ((1e-9,),):
        if report["samples"] and resolved():
            break
        controls = [
            point + sign * epsilon * direction
            for epsilon in epsilons
            for sign in (1, -1)
        ]
        assert all(np.linalg.norm(z) < 1 for z in controls)
        carries, parameters = zip(*(provider.controls(z, 0, 0) for z in controls))
        for step in range(1, 3601):
            carries = tuple(ocean.prepared.step(c, parameters=p)[0] for c, p in zip(carries, parameters))
            for carry in carries:
                ocean.prepared.check_status(carry)
            if step % 360 == 0:
                report["forward_step"] = step
                report["active_epsilons"] = list(epsilons)
                save()
                print(json.dumps(dict(epsilons=epsilons, step=step)), flush=True)
        observations = [ocean.observe(carry) for carry in carries]
        for index, epsilon in enumerate(epsilons):
            plus, minus = [float(target - observations[2 * index + k][ocean.amoc_index]) for k in (0, 1)]
            fd = (plus - minus) / (2 * epsilon)
            report["samples"].append(
                dict(
                    epsilon=epsilon,
                    plus=plus,
                    minus=minus,
                    derivative=fd,
                    passed=bool(np.isclose(fd, derivative, rtol=2e-3, atol=1e-8)),
                    remainder=abs(plus - value - epsilon * derivative),
                )
            )
            for offset, sign in enumerate(("plus", "minus")):
                carry, parameter = carries[2 * index + offset], parameters[2 * index + offset]
                path = directory / f"{epsilon}-{sign}-final.npz"
                arrays = {name: np.asarray(item) for name, item in carry.variables.items()}
                arrays.update(
                    failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration)
                )
                arrays.update(
                    {"parameter_" + name: np.asarray(item) for name, item in parameter.items() if item is not None}
                )
                np.savez_compressed(path, **arrays)
                report["snapshots"].append(
                    dict(
                        epsilon=epsilon,
                        sign=sign,
                        controls=controls[2 * index + offset].tolist(),
                        path=str(path),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                )
        save()
        del carries, parameters, observations
    passed = resolved()
    report["checks"] = [
        dict(name="constraint cost-start directional plateau", passed=report["plateau_passed"]),
        dict(name="constraint cost-start directional Taylor", passed=report["taylor_passed"]),
    ]
    report["status"] = "passed" if passed else "stopped_derivative_gate"
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
