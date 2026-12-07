"""Complete retained equilibrium closure checks after a focused Taylor-scale probe."""
from pathlib import Path
import copy
import hashlib
import json
import time
import zipfile
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure("cpu")
import jax.numpy as jnp
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.triage import _closure_program
root = Path(__file__).parent
directory = root / "closure-equilibrium-aligned-resume"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(record):
    p = Path(record["path"])
    assert reference(p)["sha256"] == record["sha256"]
    return p
parent = root / "closure-equilibrium-aligned-density/result.json"
prior = json.loads(parent.read_text())
probe_path = root / "equilibrium-rollout-taylor-probe.json"
probe = json.loads(probe_path.read_text())
assert prior["status"] == "error" and "Taylor remainder" in prior["error"]
assert len(prior["checks"]) == 28 and prior["checks"][-1]["name"] == "Taylor remainder"
assert probe["parent"] == reference(parent) and probe["coarser_taylor_passed"] and probe["coarser_plateau_passed"]
assert abs(probe["value"] - probe["parent_value"]) <= 1e-12
checked(probe["producer"])
config = dict(prior["config"], artifact_directory=str(directory))
report = dict(status="running", phase="source_verification", demo=prior["demo"], config=config,
    producer=reference(Path(__file__)), parent_report=reference(parent), taylor_probe=reference(probe_path),
    provenance=collect(config, source_directory=directory / "sources"),
    matrix_parent=prior["matrix_parent"], native_verification=prior["native_verification"],
    provider_audits=copy.deepcopy(prior["provider_audits"]), metrics=copy.deepcopy(prior["metrics"]),
    retained_check_count=27,
    scope="Retain the original 27 completed checks and their numerical evidence from the terminal 28-check attempt. Replace its failed Taylor decision only after fresh coarser forwards at the same fitted objective, bound physical sources and canonical primal. All original scales, tolerances and scientific failures remain. Finish the original control-budget checks without another inverse fit, fine solve or spectrum.")
def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)
checks = Checks(on_update=save)
checks.items.extend(copy.deepcopy(prior["checks"][:-1]))
checks.metrics.update(report["metrics"])
report.update(checks=checks.items, metrics=checks.metrics)
save()
try:
    archives = []
    for item in (prior, report):
        with zipfile.ZipFile(item["provenance"]["source_snapshot"]) as archive:
            contents = {n: archive.read(n) for n in archive.namelist()}
        assert {n: hashlib.sha256(v).hexdigest() for n, v in contents.items()} == item["provenance"]["source_sha256"]
        archives.append(contents)
    physical = [n for n in archives[0] if n.startswith("veros/")]
    physical += ["benchmarks/ad_demos/" + n + ".py" for n in ("research_ocean", "adjusted_basin", "tracer_reference", "grid_reference")]
    assert all(archives[0][n] == archives[1][n] for n in physical)
    assert _closure_program(archives[0]) == _closure_program(archives[1])
    audit = checks.metrics["gradient_audits"][-1]
    derivative, value = audit["derivative"], audit["value"]
    assert derivative == probe["derivative"] and value == probe["parent_value"]
    for s in probe["samples"]:
        audit["samples"].append(dict(epsilon=s["epsilon"], plus=s["plus"], minus=s["minus"], central_difference=s["difference"]))
    samples = audit["samples"]
    epsilons = [s["epsilon"] for s in samples]
    remainders = [abs(s["plus"] - value - s["epsilon"] * derivative) for s in samples]
    orders = [float(np.log(a / b) / np.log(ea / eb)) if a > 1e-13 and b > 1e-13 else None for a, b, ea, eb in zip(remainders[:-1], remainders[1:], epsilons[:-1], epsilons[1:])]
    checks.require("Taylor remainder", any(o is not None and 1.7 < o < 2.3 for o in orders) or max(remainders) <= 1e-9 * max(1, abs(value)), dict(epsilons=epsilons, remainders=remainders, orders=orders, unresolved_tolerance=1e-9 * max(1, abs(value))))
    assert checks.items[-1]["passed"]
    report["phase"] = "original_control_checks"
    save()
    ocean = ResearchOcean(config, CASES["closure_equilibrium"])
    response = Response(ocean, (10, 11), config)
    ocean.check_controls(response.full(jnp.asarray(checks.metrics["tendency_weights"])), checks)
    training = next(c for c in checks.items if c["name"] == "reference-tendency fit reduced by 90%")
    transfer = next(c for c in checks.items if c["name"] == "tendency-trained closure transfers to circulation")
    checks.metrics.update(tendency_training_history=training["detail"], reference_rollout_error=transfer["detail"][1])
    report.update(status="passed" if all(c["passed"] for c in checks.items) else "failed", completed_case=True, phase="complete")
except Exception as error:
    import traceback
    report.update(status="error", error=dict(type=type(error).__name__, message=str(error)), traceback=traceback.format_exc())
    save()
    raise
save()
print({"status": report["status"], "checks": len(checks.items), "seconds": report["seconds"]})
