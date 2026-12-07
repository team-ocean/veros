"""Screen the original overturning scalar gates using retained heat-audit curves."""

from pathlib import Path
import hashlib
import json
import math
import time

root = Path(__file__).resolve().parent
paths = [root / name / "result.json" for name in ("public-tke-terminal-objective", "public-tke-terminal-scale-audit")]
trajectory, audit = (json.loads(path.read_text()) for path in paths)
assert trajectory["status"] == audit["status"] == "passed"
assert audit["parent"]["sha256"] == hashlib.sha256(paths[0].read_bytes()).hexdigest()
assert trajectory["config"] == audit["config"]
output = root / "terminal-overturning-scale-preflight.json"
assert not output.exists()
started = time.perf_counter()
terminal = trajectory["measurements"][-1]
baseline, derivative = terminal["amoc_value"], -terminal["amoc_jvp"]
value = 0.9 * baseline - baseline
scales = audit["metrics"]["gradient_audits"][0]["samples"]
samples = []
for index in range(0, len(audit["evaluations"]), 2):
    plus, minus = audit["evaluations"][index : index + 2]
    assert plus["status"] == minus["status"] == "completed"
    epsilon = scales[index // 2]["epsilon"]
    samples.append(
        dict(epsilon=epsilon, amoc_plus=plus["observations"][-1]["amoc"], amoc_minus=minus["observations"][-1]["amoc"])
    )
samples.extend(
    {key: row[key] for key in ("epsilon", "amoc_plus", "amoc_minus")} for row in terminal["finite_differences"]
)
for row in samples:
    epsilon = row["epsilon"]
    fd = -(row["amoc_plus"] - row["amoc_minus"]) / (2 * epsilon)
    remainder = abs(-(row["amoc_plus"] - baseline) - epsilon * derivative)
    row.update(
        central_difference=fd, remainder=remainder, matched=abs(fd - derivative) <= 1e-8 + 2e-3 * abs(derivative)
    )
orders = [
    (
        math.log(a["remainder"] / b["remainder"]) / math.log(a["epsilon"] / b["epsilon"])
        if min(a["remainder"], b["remainder"]) > 1e-13
        else None
    )
    for a, b in zip(samples, samples[1:])
]
matches = sum(row["matched"] for row in samples)
taylor = any(order is not None and 1.7 < order < 2.3 for order in orders) or max(
    row["remainder"] for row in samples
) <= 1e-9 * max(1, abs(value))
report = dict(
    status="measured",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    constraint_value=value,
    directional_jvp=derivative,
    samples=samples,
    taylor_orders=orders,
    finite_difference_matches=matches,
    finite_difference_plateau_passed=matches >= 2,
    taylor_passed=taylor,
    completed_case=False,
    full_control_gradient_verified=False,
    ocean_steps=0,
    seconds=time.perf_counter() - started,
    scope="Reuse all retained signed forcing curves and the independent streamed overturning tangent "
    "to screen the original scalar plateau/Taylor criteria before a new gradient campaign. This is a "
    "directional preflight; it supplies no full overturning control gradient or checkpoint adjoint. "
    "The matching plateau does not clear the failed Taylor criterion. Preserve every original scale.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(matches=matches, taylor_passed=taylor, ocean_steps=0)))
