"""Probe the last predeclared grid-control scales above the observed repeat-value discrepancy."""

from pathlib import Path
import ast
import hashlib
import json
import shutil
import sys
import time
import traceback
import zipfile

root = Path(__file__).resolve().parent
parent = root / "geometry-trajectory-validation-resume/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "error" and "finite-difference plateau" in prior["error"]
assert len(prior["checks"]) == 26 and not prior["checks"][24]["passed"]
audit = prior["metrics"]["gradient_audits"][1]
directory = root / "geometry-trajectory-grid-final-scales"
assert not directory.exists()
directory.mkdir()
physics = directory / "physics"
with zipfile.ZipFile(prior["provenance"]["source_snapshot"]) as archive:
    for name, digest in prior["provenance"]["source_sha256"].items():
        contents = archive.read(name)
        assert hashlib.sha256(contents).hexdigest() == digest, name
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        target = physics / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents)
    program = ast.parse(archive.read("benchmarks/ad_demos/research.py"))
for name, digest in prior["provenance"]["native_extensions"].items():
    contents = Path(name).read_bytes()
    assert hashlib.sha256(contents).hexdigest() == digest
    (physics / name).write_bytes(contents)
shutil.copyfile("veros/setups/global_4deg/assets.json", physics / "veros/setups/global_4deg/assets.json")
sys.path.insert(0, str(physics))
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response

started = time.perf_counter()
config = dict(prior["config"], artifact_directory=str(directory))
output = directory / "result.json"
report = dict(
    status="running",
    config=config,
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    prior_finer_probe=dict(
        path=str(root / "geometry-trajectory-grid-finer-probe/result.json"),
        sha256=hashlib.sha256((root / "geometry-trajectory-grid-finer-probe/result.json").read_bytes()).hexdigest(),
    ),
    retained_derivative=audit["derivative"],
    retained_primal=audit["value"],
    samples=[],
    new_objective_derivative_products=0,
    completed_case=False,
    stopping_rule="Probe 1e-9, 3e-10, 1e-10. Stop early only after two consecutive native "
    "finite differences match at rtol=2e-3/atol=1e-8 and their Taylor remainders resolve "
    "second order or the original floor. Otherwise retain all three pairs.",
    scope="Supplementary forward-only diagnostic at the exact failed thirty-day grid objective. "
    "All Python numerical and analysis sources are restored from the original archive, with matching "
    "native extensions. Preserve every original and earlier finer-scale failure, and the original failed "
    "audit; no full case or design acceptance follows from this probe alone.",
)
for name, digest in prior["provenance"]["source_sha256"].items():
    if name.startswith("veros/") or name in (
        "benchmarks/ad_demos/research_ocean.py",
        "benchmarks/ad_demos/responses.py",
        "benchmarks/ad_demos/geometry_setup.py",
        "benchmarks/ad_demos/geometry_response.py",
        "benchmarks/ad_demos/geometry_reference.py",
        "benchmarks/ad_demos/grid_reference.py",
        "benchmarks/ad_demos/finite_response.py",
        "benchmarks/ad_demos/common.py",
    ):
        assert report["provenance"]["source_sha256"][name] == digest, name


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    response = Response(ocean, jnp.asarray([12, 13, 14, 15]), config)
    assert response.steps * ocean.dt / 86400 == 30
    assert dict(ocean.sim.state.settings.items()) == prior["native_model_settings"]
    fit = jnp.asarray(prior["metrics"]["fitted"])
    point = jnp.asarray(audit["point"])
    function = next(node for node in ast.walk(program) if isinstance(node, ast.FunctionDef) and node.name == "accuracy")
    namespace = dict(fit=fit, ocean=ocean, response=response, checks=Checks(on_update=save), jnp=jnp, np=np)
    source = directory / "archived-accuracy.py"
    source.write_text(ast.unparse(function) + "\n")
    assert ast.dump(ast.parse(source.read_text()).body[0], include_attributes=False) == ast.dump(
        function, include_attributes=False
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    accuracy = namespace["accuracy"]
    value = float(accuracy(point))
    report["canonical_value"] = value
    report["archived_accuracy"] = dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    assert np.isclose(value, audit["value"], rtol=1e-10, atol=1e-9)
    report["canonical_repeat_discrepancy"] = abs(value - audit["value"])
    report["nominal_absolute_derivative_tolerance"] = 1e-8 + 2e-3 * abs(audit["derivative"])
    save()
    for epsilon in (1e-9, 3e-10, 1e-10):
        plus, minus = float(accuracy(point + epsilon)), float(accuracy(point - epsilon))
        derivative = (plus - minus) / (2 * epsilon)
        remainder = abs(plus - audit["value"] - epsilon * audit["derivative"])
        report["samples"].append(
            dict(
                epsilon=epsilon,
                plus=plus,
                minus=minus,
                central_difference=derivative,
                remainder=remainder,
                matches=bool(np.isclose(derivative, audit["derivative"], rtol=2e-3, atol=1e-8)),
            )
        )
        save()
        pair = report["samples"][-2:]
        if len(pair) == 2 and all(item["matches"] for item in pair):
            a, b = pair
            order = (
                np.log(a["remainder"] / b["remainder"]) / np.log(a["epsilon"] / b["epsilon"])
                if min(a["remainder"], b["remainder"]) > 1e-13
                else None
            )
            if (
                order is not None
                and 1.7 < order < 2.3
                or max(item["remainder"] for item in pair) <= 1e-9 * max(1, abs(audit["value"]))
            ):
                report["resolved_narrow_neighborhood"] = True
                break
    report.update(status="measured", finite_difference_matches=sum(item["matches"] for item in report["samples"]))
    report.setdefault("resolved_narrow_neighborhood", False)
except Exception as error:
    report.update(status="error", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
save()
print(
    dict(
        status=report["status"],
        seconds=report["seconds"],
        matches=report.get("finite_difference_matches"),
        error=report.get("error"),
    )
)
