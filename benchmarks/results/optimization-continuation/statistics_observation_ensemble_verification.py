"""Independently verify the finished statistical observation program and damaged copies."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from benchmarks.ad_demos.observation_evidence import verify_observation_completion

root = Path(__file__).resolve().parent
parent = root / "statistics-observation-ensemble-completion/result.json"
original = json.loads(parent.read_text())
output = root / "statistics-observation-ensemble-verification.json"
assert not output.exists()
started = time.perf_counter()
baseline = verify_observation_completion(root.parent, parent)
assert baseline["valid"], baseline
mutations = {
    "status": lambda d: d.update(status="passed"),
    "unfinished": lambda d: d.update(completed_case=False),
    "sample_count": lambda d: d.update(completed_ensemble_samples=63),
    "parent_digest": lambda d: d["parents"][0].update(sha256="changed"),
    "configuration": lambda d: d["config"].update(physics="tke"),
    "retained_prefix": lambda d: d["checks"][0].update(passed=False),
    "target_failure": lambda d: d["checks"][18].update(passed=True),
    "missing_check": lambda d: d["checks"].pop(0),
    "prefix_length": lambda d: d.update(retained_original_checks=19),
    "climate_seed": lambda d: d["forward_evaluations"][-1].update(seed=72),
    "climate_windows": lambda d: d["forward_evaluations"][-1].update(n_windows=16),
    "climate_burnin": lambda d: d["forward_evaluations"][-1].update(burnin_steps=0),
    "event_threshold": lambda d: d["forward_evaluations"][-1]["thresholds"].__setitem__(0, 0.0),
    "climate_control": lambda d: d["forward_evaluations"][-1]["full_controls"].__setitem__(2, 0.0),
    "climate_statistic": lambda d: d["forward_evaluations"][-1]["statistics"][0].__setitem__(19, 0.0),
    "missing_climate": lambda d: d["forward_evaluations"].pop(),
    "duplicate_mapping": lambda d: d["new_ensemble_records"][-1].update(index=62),
    "profile_mapping": lambda d: d["new_ensemble_records"][0].update(reused_profile=False),
    "reported_variance": lambda d: d["checks"][-1]["detail"].update(empirical=0.0),
    "reported_interval": lambda d: d["checks"][-1]["detail"].update(confidence_bounds=[0.0, 1.0]),
    "final_outcome": lambda d: d["checks"][-1].update(passed=not d["checks"][-1]["passed"]),
    "source_manifest": lambda d: d["provenance"]["source_sha256"].update({"veros/integration.py": "changed"}),
    "runtime": lambda d: d["provenance"]["versions"].update(scipy="changed"),
    "producer": lambda d: d["producer"].update(sha256="changed"),
    "posterior_seed": lambda d: d["metrics"].update(nonlinear_ensemble_seed=28),
    "measurement_model": lambda d: d["metrics"].update(correlated_errors=True),
    "selection": lambda d: d["metrics"]["selected_T_S_indices"].__setitem__(0, 0),
    "model_settings": lambda d: d["metrics"]["model_settings"].update(dt_tracer=1.0),
}
rejected = []
with tempfile.TemporaryDirectory(prefix="observation-evidence-", dir=root) as temporary:
    directory = Path(temporary)
    report_path = directory / "result.json"
    for name, mutate in mutations.items():
        damaged = deepcopy(original)
        mutate(damaged)
        report_path.write_text(json.dumps(damaged))
        proof = verify_observation_completion(root.parent, report_path)
        assert not proof["valid"], name
        rejected.append(dict(name=name, reason=proof.get("reason")))
    with np.load(original["complete_ensemble"]["path"]) as data:
        actual = {name: data[name] for name in data.files}
    for name in ("statistics", "predictions", "controls", "full_controls", "covariance", "confidence_bounds"):
        changed = {key: value.copy() for key, value in actual.items()}
        changed[name].flat[-1] += 0.01
        path = directory / "changed.npz"
        np.savez_compressed(path, **changed)
        damaged = deepcopy(original)
        damaged["complete_ensemble"] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        report_path.write_text(json.dumps(damaged))
        proof = verify_observation_completion(root.parent, report_path)
        assert not proof["valid"], name
        rejected.append(dict(name="array_" + name, reason=proof.get("reason")))
    changed = dict(actual, statistics=actual["statistics"][:63])
    np.savez_compressed(path, **changed)
    damaged["complete_ensemble"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    report_path.write_text(json.dumps(damaged))
    proof = verify_observation_completion(root.parent, report_path)
    assert not proof["valid"]
    rejected.append(dict(name="array_missing_sample", reason=proof.get("reason")))
report = dict(
    status="passed",
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    verifier=dict(
        path="benchmarks/ad_demos/observation_evidence.py",
        sha256=hashlib.sha256(Path("benchmarks/ad_demos/observation_evidence.py").read_bytes()).hexdigest(),
    ),
    validation=baseline,
    rejected_damage=rejected,
    seconds=time.perf_counter() - started,
    scope="Complete original numerical program on its archived physical source and declared basin. "
    "The failed 20% information target remains an ordinary scientific failure. Independent "
    "reconstruction and damaged-copy checks do not establish current-source or global support.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(
    json.dumps(
        dict(
            status=report["status"],
            samples=baseline["samples"],
            rejected=len(rejected),
            failed_checks=baseline["failed_checks"],
        )
    )
)
