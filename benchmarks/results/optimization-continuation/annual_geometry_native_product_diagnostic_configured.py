"""Verify annual native geometry-reference products on a damped numerical fixture."""

from pathlib import Path
import hashlib
import time

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import json
import sys
import numpy as np
sys.path.insert(0, str(Path("test").resolve()))
from adjusted_geometry_reference_test import owner
from benchmarks.ad_demos.geometry_reference import RefinedGeometry, evaluate
from veros.adjustment import ImplicitResponse
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
import jax.numpy as jnp

root = Path(__file__).parent
path = root / "annual-geometry-native-product-diagnostic.json"
assert not path.exists()
started = time.perf_counter()
report = dict(status="running", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), provenance=collect(dict(setup="forward_gradient_test", device="cpu"), source_directory=root / "annual-geometry-native-product-diagnostic-sources"), probes=[])

def save():
    report["seconds"] = time.perf_counter() - started
    write_result(path, report)

def probe(self, state, inputs):
    report["state_size"] = state.size
    report["root"] = {k:v for k,v in self.solve(inputs).items() if k in ("residual", "converged", "stopping", "residual_history")}
    for label, direction in (("random", np.random.default_rng(19).normal(size=state.size)), ("sine", np.sin(np.arange(state.size)+1)), ("zero", np.zeros(state.size))):
        product = np.asarray(self.product(state, inputs, direction, np.zeros_like(inputs)))
        report["probes"].append(dict(label=label, finite=bool(np.isfinite(product).all()), nonfinite=int(np.count_nonzero(~np.isfinite(product))), nonzero=int(np.count_nonzero(product)), maximum=float(np.max(abs(product))), norm=float(np.linalg.norm(product))))
        save()
    report["status"] = "measured"
    save()
    raise RuntimeError("Annual native products retained before eigensolver execution")

ImplicitResponse.stability = probe
save()
ocean = owner(annual=True)
reference = RefinedGeometry(ocean, 2)
ocean._geometry_references, ocean._geometry_errors = {2: reference}, {}
carry = ocean.prepared.with_vertical_grid(ocean.initial, widths=ocean.initial.variables.dzt + 0.3*jnp.asarray([40.0, -40.0]))
try:
    evaluate(ocean, carry, parameters={}, refinement=2, response="seasonal", steps=360)
except Exception as error:
    assert report["status"] == "measured", str(error)
    report["public_stop"] = str(error)
    save()
