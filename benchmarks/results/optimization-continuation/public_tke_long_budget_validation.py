"""Extend independently reconstructed turbulence budgets to retained ten-year states."""

from pathlib import Path
import ast
import hashlib
import json
import time

import numpy as np

root = Path(__file__).resolve().parent
names = [
    "public-tke-terminal-objective/result.json",
    "public-tke-terminal-accepted-point/result.json",
    "public-tke-terminal-heat-second-step/result.json",
    "public-tke-terminal-constraint-radial-witness/result.json",
    "positive-tke-stock-budget-verification.json",
]
paths = [root / name for name in names]
zero, accepted, second, witness, verified = [json.loads(path.read_text()) for path in paths]
assert zero["status"] == second["status"] == witness["status"] == verified["status"] == "passed"
assert accepted["status"] == "stopped_derivative_gate"
output = root / "public-tke-long-budget-validation.json"
assert not output.exists()
started = time.perf_counter()
producer = verified["producer"]
assert hashlib.sha256(Path(producer["path"]).read_bytes()).hexdigest() == producer["sha256"]
function = next(
    node
    for node in ast.parse(Path(producer["path"]).read_bytes()).body
    if isinstance(node, ast.FunctionDef) and node.name == "budgets"
)
namespace = dict(np=np)
exec(compile(ast.Module(body=[function], type_ignores=[]), producer["path"], "exec"), namespace)
budget = namespace["budgets"]
records = []
for step in (1200, 2400, 3600):
    reference = next(ref for ref in zero["state_snapshots"] if ref["label"] == f"state-{step}-base")
    records.append(("zero", step, [0.0] * 4, reference))
records.append(
    (
        "heat_accepted_one",
        3600,
        accepted["control_point"],
        next(ref for ref in accepted["state_snapshots"] if ref["label"] == "state-3600-base"),
    )
)
records.append(("heat_accepted_two", 3600, second["heat_controls"], second["evaluations"][-1]["snapshots"][-1]))
records.append(("amoc_feasible_witness", 3600, witness["controls"], witness["endpoint"]))
report = dict(
    status="measured",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    budget_function_source=producer,
    budget_function_ast_sha256=hashlib.sha256(ast.dump(function).encode()).hexdigest(),
    samples=[],
    checks=[],
    ocean_steps=0,
    adopted=False,
    completed_case=False,
    scope="Independent source-minus-sink TKE/EKE closure at retained ten-year baseline and ordinary "
    "optimization/witness endpoints, using the exact previously verified NumPy reconstruction. "
    "Report energy signs separately. This does not verify total ocean energy closure, full TKE "
    "positivity, a physical adoption decision or completion of any optimization program.",
)
settings = zero["response_settings"]
for label, step, controls, reference in records:
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
    with np.load(reference["path"]) as data:
        state = {name: data[name] for name in data.files}
    assert state["failure_code"] == 0
    assert np.isclose(float(state["time"]), (360 + step) * 86400)
    reconstructed = budget(state, settings)
    tau = int(state["tau"])
    width = state["dzw"].copy()
    width[-1] *= 0.5
    volume = state["area_t"][2:-2, 2:-2, None] * width * state["maskW"][2:-2, 2:-2]
    signs = {}
    for name in ("tke", "eke"):
        energy = state[name][2:-2, 2:-2, :, tau]
        signs[name] = dict(
            minimum=float(np.min(energy[volume > 0])),
            negative_volume_fraction=float(np.sum(volume * (energy < 0)) / volume.sum()),
            signed_mean=float(np.sum(volume * energy) / volume.sum()),
        )
        report["checks"].append(
            dict(
                name=label + " " + name + " budget",
                step=step,
                passed=reconstructed[name]["passed"],
                detail=reconstructed[name],
            )
        )
    report["samples"].append(
        dict(label=label, step=step, controls=controls, state=reference, budgets=reconstructed, energy_signs=signs)
    )
report.update(
    all_sampled_turbulence_budgets_pass=all(item["passed"] for item in report["checks"]),
    full_tke_positivity=all(row["energy_signs"]["tke"]["minimum"] >= 0 for row in report["samples"]),
    seconds=time.perf_counter() - started,
)
output.write_text(json.dumps(report, indent=2) + "\n")
assert report["all_sampled_turbulence_budgets_pass"], report["checks"]
print(
    json.dumps(
        dict(
            budgets=len(report["checks"]),
            all_pass=True,
            full_tke_positivity=report["full_tke_positivity"],
            ocean_steps=0,
            seconds=report["seconds"],
        )
    )
)
