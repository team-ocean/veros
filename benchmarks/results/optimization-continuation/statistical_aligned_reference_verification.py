"""Verify the completed statistical reference and reject damaged evidence."""

from pathlib import Path
import copy
import hashlib
import json
import tempfile
import time

import numpy as np
from benchmarks.ad_demos.statistical_evidence import verify_aligned_reference

root = Path(__file__).resolve().parent
output = root / "statistical-aligned-reference-verification.json"
assert not output.exists()
parent = root / "closure-statistics-aligned-reference-baseline-current/result.json"
original = json.loads(parent.read_text())
started = time.perf_counter()
verified = verify_aligned_reference(root, str(parent))
assert verified["valid"], verified.get("reason")
report = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    helper=dict(path=str(Path("benchmarks/ad_demos/statistical_evidence.py").resolve()), sha256=hashlib.sha256(Path("benchmarks/ad_demos/statistical_evidence.py").read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    verification=verified,
    mutations=[],
    new_ocean_evaluations=0,
    scope="Aligned fine statistical reference only; no complete closure-case acceptance or fresh dominant-spectrum search.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    output.write_text(json.dumps(report, indent=2) + "\n")


save()
with tempfile.TemporaryDirectory(prefix="statistical-reference-proof-", dir=root) as temporary:
    scratch = Path(temporary)

    def reject(name, mutate):
        damaged = copy.deepcopy(original)
        mutate(damaged)
        path = scratch / (name + ".json")
        path.write_text(json.dumps(damaged))
        result = verify_aligned_reference(scratch, path.name)
        assert not result["valid"], name
        report["mutations"].append(dict(name=name, rejected=True, reason=result.get("reason")))
        save()

    reject("incomplete", lambda d: d.update(reference_completed=False))
    reject("failed_status", lambda d: d.update(status="error"))
    reject("changed_setup", lambda d: d["config"].update(setup="global_4deg"))
    reject("broken_parent_hash", lambda d: d["parent"].update(sha256="0" * 64))
    reject("additional_physical_change", lambda d: d["physical_source_changes"].append("veros/ocean_response.py"))
    reject("broken_target_hash", lambda d: d["target_snapshot"].update(sha256="0" * 64))
    reject("missing_fine_start", lambda d: d["fine_state_relaxations"].pop())
    reject("same_fine_initial_state", lambda d: d["fine_state_relaxations"].__setitem__(1, copy.deepcopy(d["fine_state_relaxations"][0])))
    reject("unresolved_pair", lambda d: d["metrics"]["refined_reference"]["adjusted_responses"][0].update(stability_residual=1e-3))
    reject("unstable_radius", lambda d: d["metrics"]["refined_reference"]["adjusted_responses"][0].update(spectral_radius=1.01))
    reject("unresolved_sensitivity", lambda d: d["metrics"]["refined_reference"]["adjusted_responses"][0].update(sensitivity_residual=1e-3))
    reject("short_sampling_budget", lambda d: d["metrics"]["refined_reference"]["adjusted_responses"][0].update(n_windows=8))
    reject("short_burnin", lambda d: d["metrics"]["refined_reference"]["adjusted_responses"][0].update(burnin_steps=2880))
    reject("wrong_climate_seeds", lambda d: d["metrics"]["refined_reference"]["adjusted_responses"][0].update(independent_seeds=[0, 1, 2, 3]))
    reject("failed_native_holdout", lambda d: d["provider_audits"][0]["holdouts"][0].update(relative_error=1e-4))
    reject("incomplete_climate", lambda d: d["forward_climates"][0].update(status="running"))
    reject("missing_climate", lambda d: d["metrics"]["refined_reference"]["adjusted_responses"][0]["independent_forward_statistics"].pop())
    reject("inconsistent_climate_progress", lambda d: d["forward_climates"][0]["statistics"][0].__setitem__(0, 10000))

    def shifted_faces(d):
        metadata = d["metrics"]["refined_reference"]
        with np.load(metadata["dataset"]) as data:
            arrays = {key: data[key] for key in data.files}
        arrays["fine_xu"] = arrays["fine_xu"] + 10000
        target = scratch / "shifted-faces.npz"
        np.savez_compressed(target, **arrays)
        metadata.update(dataset=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest())

    reject("shifted_fine_domain", shifted_faces)

    def altered_instrumentation(d):
        record = d["forward_instrumentation"]["snapshot"]
        contents = Path(record["path"]).read_text().replace("for index in range(4):", "for index in range(1):")
        target = scratch / "changed-numerical-program.py"
        target.write_text(contents)
        record.update(path=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest())

    reject("changed_forward_numerical_program", altered_instrumentation)
report["status"] = "passed"
save()
print(dict(status=report["status"], damaged_copies=len(report["mutations"]), seconds=report["seconds"]))
