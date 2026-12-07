"""Measure floating input resolution around the preserved annual product."""

from pathlib import Path
import hashlib
import json

import numpy as np

root = Path(__file__).resolve().parent
parent_path = root / "global-seasonal-prepared-product-audit-gpu/result.json"
parent = json.loads(parent_path.read_text())
record = parent["native_product"]
assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
with np.load(record["path"]) as archive:
    state, direction, product, value = [archive[name] for name in ("state", "direction", "product", "value")]
assert state.dtype == direction.dtype == product.dtype == np.float64
assert np.isfinite(product).all() and abs(np.linalg.norm(direction)-1) < 1e-12
unit_relative_output_scale = float(np.linalg.norm(value)/np.linalg.norm(product))
samples = []
for epsilon in [1e-3, 1e-5, 1e-8, 1e-10, 1e-12, 1e-14, 1e-16, 1e-18, 1e-20, 1e-24, 1e-28, 1e-32, unit_relative_output_scale, 2e-3*unit_relative_output_scale]:
    plus, minus = state+epsilon*direction, state-epsilon*direction
    represented = (plus-minus)/(2*epsilon)
    samples.append(dict(epsilon=epsilon, changed_plus_coordinates=int(np.count_nonzero(plus != state)), changed_minus_coordinates=int(np.count_nonzero(minus != state)), relative_direction_error=float(np.linalg.norm(represented-direction)), predicted_relative_output_increment=float(epsilon/unit_relative_output_scale)))
output = root / "annual-product-input-resolution.json"
assert not output.exists()
output.write_text(json.dumps(dict(status="measured", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()), product=record, tangent_norm=float(np.linalg.norm(product)), baseline_output_norm=float(np.linalg.norm(value)), unit_relative_output_scale=unit_relative_output_scale, samples=samples, new_ocean_steps=0, completed_case=False, scope="Saved float64 input-rounding measurements only. Compare the normalized root-residual direction with its actually represented central perturbation. The output-change scales come from the recorded linear product; they are not additional acceptance tolerances. This documents conditioning and does not prove absence of a root, invariant climate, or derivative at other states."),indent=2)+"\n")
print(json.dumps(dict(unit_relative_output_scale=unit_relative_output_scale, samples=samples[-2:])))
