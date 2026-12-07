"""Check coarse control topology around the unresolved fitted grid derivative."""

from pathlib import Path
import hashlib
import json
import time
import traceback

from benchmarks.ad_demos.baseline import configure
configure("cpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response

root = Path(__file__).resolve().parent
parent_path = root / "geometry-trajectory-current-grid-audit-expanded-memory/result.json"
parent = json.loads(parent_path.read_text())
fit_path = Path(parent["parent"]["path"])
assert hashlib.sha256(fit_path.read_bytes()).hexdigest() == parent["parent"]["sha256"]
fit_report = json.loads(fit_path.read_text())
directory = root / "geometry-grid-control-topology-verified"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
config = dict(parent["config"], artifact_directory=str(directory))
started = time.perf_counter()
report = dict(
    status="running", config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (parent_path, fit_path, root / "geometry-grid-control-topology/result.json", root / "geometry_grid_control_topology.py")],
    provenance=collect(config, source_directory=directory / "sources"), samples=[], new_ocean_steps=0, completed_case=False,
    scope="At the saved four-control fitted geometry point, build the native coarse controls at each of the "
          "nine original grid-audit scales, without integrating or differentiating. Compare wet masks, kbot and "
          "zero/one partial-cell fraction sets against the baseline, and check construction failure codes. "
          "This tests discrete changes in coarse input geometry only; it does not cover refined references, "
          "limiter branches, pressure tolerances or topology during the thirty-day response.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    response = Response(ocean, jnp.asarray([12, 13, 14, 15]), config)
    fit = jnp.asarray(fit_report["metrics"]["fitted"])
    assert float(fit[2]) == parent["point"][0]
    carry, _ = ocean.controls(response.full(fit))
    names = ("maskT", "maskU", "maskV", "maskW", "kbot", "hfacT", "hfacU", "hfacV")
    baseline = {name: np.asarray(getattr(carry.variables, name)) for name in names}
    report["baseline_failure_code"] = int(carry.failure_code)
    assert report["baseline_failure_code"] == 0
    report["point"] = fit.tolist()
    report["model_settings"] = dict(ocean.sim.state.settings.items())
    target = directory / "baseline.npz"
    np.savez_compressed(target, **baseline)
    report["baseline"] = dict(path=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    for epsilon in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6):
        for sign in (-1, 1):
            candidate = fit.at[2].add(sign * epsilon)
            carry, _ = ocean.controls(response.full(candidate))
            row = dict(epsilon=epsilon, sign=sign, failure_code=int(carry.failure_code), fields=[])
            for name, original in baseline.items():
                values = np.asarray(getattr(carry.variables, name))
                assert np.isfinite(values).all()
                field = dict(field=name, maximum_change=float(np.max(abs(values.astype(float) - original.astype(float)))))
                if name.startswith("hfac"):
                    field.update(changed_zero_set=int(np.count_nonzero((values == 0) != (original == 0))),
                                 changed_one_set=int(np.count_nonzero((values == 1) != (original == 1))))
                else:
                    field["changed_coordinates"] = int(np.count_nonzero(values != original))
                row["fields"].append(field)
            report["samples"].append(row)
            save()
    report.update(status="measured", phase="complete")
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
