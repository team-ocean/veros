"""Bind corrected seasonal state and native stability evidence before case acceptance."""

from pathlib import Path
import hashlib
import json

import numpy as np

from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).parent
output = root / "aligned-seasonal-progress.json"
assert not output.exists()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(record):
    path = Path(record["path"])
    assert reference(path)["sha256"] == record["sha256"]
    return path


state_path = root / "aligned-fine-seasonal-root.json"
state = json.loads(state_path.read_text())
assert state["root_converged"] and state["independent_state_residual"] < 1e-10
with np.load(checked(state["state_snapshot"])) as data:
    residual = float(np.max(abs(data["mapped_state"] - data["state"])))
assert residual == state["residual"] == state["independent_state_residual"]
stability_path = root / "aligned-fine-seasonal-recycled-refined-stability.json"
stability = json.loads(stability_path.read_text())
assert stability["status"] == "passed" and stability["stability_verified"]
assert stability["state_snapshot"] == state["state_snapshot"]
assert len(stability["independent_checks"]) == 4
assert max(check["residual"] for check in stability["independent_checks"]) < 1e-5
with np.load(checked(stability["eigenpair_snapshot"])) as data:
    assert data["values"].shape == (4,) and data["vectors"].shape == (76032, 4)
    assert np.isfinite(data["values"]).all() and np.isfinite(data["vectors"]).all()
    assert float(np.max(abs(data["values"]))) == stability["spectral_radius"] < 1
physics = [name for name in state["provenance"]["source_sha256"] if name.startswith("veros/")]
physics += ["benchmarks/ad_demos/" + name + ".py" for name in ("research_ocean", "adjusted_basin", "grid_reference")]
assert all(state["provenance"]["source_sha256"][name] == stability["provenance"]["source_sha256"][name] for name in physics)
prefix = json.loads(checked(stability["recycled_parent"]).read_text())
previous = json.loads(checked(stability["continuation_parent"]).read_text())
products = prefix["products"] + previous["products"] + stability["products"]
assert len(products) == 58
for product in products:
    checked(product["snapshot"])
guard_paths = [root / (name + "-guard.json") for name in (
    "aligned-fine-seasonal-stability", "aligned-fine-seasonal-recycled-stability",
    "aligned-fine-seasonal-recycled-refined-stability",
)]
guards = [json.loads(path.read_text()) for path in guard_paths]
assert guards[0]["status"] == "resource_stop" and guards[0]["stop_reason"] == "timeout"
result = dict(
    status="passed", producer=reference(Path(__file__)),
    state_gate=dict(evidence=reference(state_path), tolerance=1e-10, residual=residual, passed=True),
    stability_gate=dict(evidence=reference(stability_path), tolerance=1e-5,
                        maximum_fresh_native_residual=stability["stability_residual"],
                        spectral_radius=stability["spectral_radius"], passed=True),
    verified_native_basis_products=len(products), final_stage_reused_products=stability["reused_native_products"],
    final_stage_new_basis_products=stability["new_basis_products"], fresh_eigenpair_product_calls=6,
    source_physics_checked=physics, guards=[reference(path) for path in guard_paths],
    guarded_stability_seconds=sum(guard["resource_budget"]["seconds"] for guard in guards),
    implicit_sensitivity_verified=False, closure_case_completed=False, matrix_cases_cleared=0,
    next_gate="Complete and independently verify the corrected seasonal closure program, including original "
    "starting-state independence, implicit sensitivities, training and circulation-transfer checks.",
    scope="Corrected fine native state and largest-modulus Krylov/Ritz stability prerequisites only. "
    "Old modes supply candidate directions; their eigenvalues are not transferred. Whole-case speedup "
    "and corrected closure acceptance remain unestablished.",
    new_ocean_operator_calls=0,
)
write_result(output, result)
print(dict(status=result["status"], state_gate=result["state_gate"], stability_gate=result["stability_gate"],
           guarded_stability_seconds=result["guarded_stability_seconds"]))
