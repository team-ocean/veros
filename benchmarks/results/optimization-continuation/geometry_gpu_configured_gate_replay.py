"""Replay the unchanged grid gradient checks with source-bound GPU measurements."""

from pathlib import Path
import hashlib
import json
import os

root = Path(__file__).resolve().parent
paths = [root / name for name in (
    "geometry-trajectory-grid-audit-deterministic-gpu/result.json",
    "geometry-grid-gpu-finer-window/result.json",
    "geometry-gpu-grid-audit-verification.json",
)]
parent, continuation, proof = [json.loads(path.read_text()) for path in paths]
assert proof["status"] == "passed" and proof["supplementary_narrow_window_resolved"]
assert not proof["original_nine_scale_gate_passed"]
for evidence in (*proof["parents"], parent["producer"], continuation["producer"]):
    assert hashlib.sha256(Path(evidence["path"]).read_bytes()).hexdigest() == evidence["sha256"]
for name in ("benchmarks/ad_demos/common.py", "benchmarks/ad_demos/finite_response.py"):
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == parent["provenance"]["source_sha256"][name]
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")
from benchmarks.ad_demos.baseline import configure
configure("gpu")
import jax
jax.config.update("jax_platform_name", "gpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.common import Checks, gradient_checks
from benchmarks.ad_demos.finite_response import ControlObjective

output = root / "geometry-gpu-configured-gate-replay.json"
assert not output.exists() and all(device.platform in ("gpu", "cuda") for device in jax.devices())
audit = parent["metrics"]["gradient_audits"][0]
point = jnp.asarray(audit["point"])
key = lambda value: np.asarray(value).tobytes()
table = {key(point): audit["value"]}
for sample in audit["samples"] + continuation["samples"]:
    epsilon = sample["epsilon"]
    table[key(point + epsilon * jnp.ones_like(point))] = sample["plus"]
    table[key(point - epsilon * jnp.ones_like(point))] = sample["minus"]
additional = [sample["epsilon"] for sample in continuation["samples"][3:]]
assert additional == [4e-10, 3e-10]


class CachedObjective(ControlObjective):
    def __init__(self):
        self.lookups = 0

    def __call__(self, value):
        self.lookups += 1
        return jnp.asarray(table[key(value)])

    def value_and_grad(self, value):
        assert key(value) == key(point)
        return jnp.asarray(audit["value"]), jnp.asarray([audit["derivative"]])

    def jvp(self, value, direction):
        assert key(value) == key(point)
        return jnp.asarray(parent["checks"][0]["detail"]["actual"]), jnp.vdot(
            jnp.asarray([parent["checks"][1]["detail"]["actual"]]), direction)


objective, checks = CachedObjective(), Checks()
gradient_checks(objective, point, checks, finer_scales=additional)
assert checks.items[:3] == parent["checks"]
assert len(checks.items) == 5 and all(check["passed"] for check in checks.items)
assert objective.lookups == 2 * (9 + len(additional))
report = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    checks=checks.items, metrics=checks.metrics, additional_gradient_scales=additional,
    source_bound_cached_value_lookups=objective.lookups, new_ocean_steps=0, new_ad_evaluations=0,
    devices=[str(device) for device in jax.devices()], completed_case=False,
    scope="Execute the current unchanged gradient_checks program on preserved native GPU measurements, "
          "using explicit additional scales 4e-10 and 3e-10. Require exact cached keys on GPU and preserve "
          "the measured three-check derivative prefix. All eleven paired scales are consumed. This verifies "
          "composition of the fitted-point configured audit, with no new ocean or AD evaluation. It does not "
          "promote the default nine-scale audit, CPU case, inverse stage, optimization or complete geometry case.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print("Configured original grid-audit checks pass from source-bound measurements")
