"""Inspect a frozen optimizer prefix without accepting a minimum or running an ocean."""

from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.optimize import nnls

root = Path(__file__).resolve().parent
directory = root / "constraint-resume-progress-diagnostics"
assert not (directory / "result.json").exists()
directory.mkdir(exist_ok=True)
source = root / "public-tke-terminal-constraint-resume/result.json"
snapshot = directory / "optimizer-prefix.json"
if not snapshot.exists():
    snapshot.write_bytes(source.read_bytes())
contents = snapshot.read_bytes()
parent = json.loads(contents)
assert parent["status"] == "running"
rows = []
for index, row in enumerate(parent["gradients"], 1):
    if row["status"] != "completed":
        continue
    point, gradient = np.asarray(row["controls"]), np.asarray(row["gradient"])
    multipliers, stationarity = nnls(np.stack((gradient, -2 * point), axis=1), point)
    complementarity = multipliers * [row["value"], 1 - point @ point]
    rows.append(dict(gradient=index, controls=row["controls"], slack_sv=row["value"], control_norm=float(np.linalg.norm(point)), stationarity_residual=float(stationarity), multipliers=multipliers.tolist(), complementarity=complementarity.tolist(), feasible=bool(row["value"] >= -1e-5 and np.linalg.norm(point) <= 1 + 1e-5), stationarity_gate_passed=bool(stationarity < 1e-3), complementarity_gate_passed=bool(np.max(abs(complementarity)) < 1e-3)))
feasible = [row for row in rows if row["feasible"]]
trials = [row for row in parent["evaluations"] if row["status"] == "completed" and row["value"] >= -1e-5 and np.linalg.norm(row["controls"]) <= 1 + 1e-5]
report = dict(status="measured", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parent=dict(path=str(snapshot), sha256=hashlib.sha256(contents).hexdigest(), original_path=str(source), reported_seconds=parent["seconds"]), new_ocean_steps=0, completed_case=False, minimum_certified=False, gradient_diagnostics=rows, feasible_completed_gradients=len(feasible), feasible_ordinary_trials=len(trials), smallest_feasible_stationarity=None if not feasible else min(row["stationarity_residual"] for row in feasible), smallest_ordinary_feasible_norm=None if not trials else min(float(np.linalg.norm(row["controls"])) for row in trials), scope="Frozen, unfinished successor prefix only. Reconstruct the original radius-one NNLS stationarity and complementarity calculations on completed adjoints, keeping the original target and tolerances. A feasible ordinary point or small residual does not certify solver completion. The supplementary cost-start finite-difference limitation remains unresolved.")
(directory / "result.json").write_text(json.dumps(report, indent=2)+"\n")
print(json.dumps({name: report[name] for name in ("feasible_completed_gradients", "feasible_ordinary_trials", "smallest_feasible_stationarity", "smallest_ordinary_feasible_norm")}))
