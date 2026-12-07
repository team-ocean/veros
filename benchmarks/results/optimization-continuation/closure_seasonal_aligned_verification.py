"""Verify a complete corrected seasonal case and reject damaged evidence copies."""

from pathlib import Path
from tempfile import TemporaryDirectory
import copy
import hashlib
import json
import time
import zipfile

import numpy as np

from benchmarks.ad_demos.baseline import configure

configure("cpu")

from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.triage import verify_aligned_seasonal_closure

root = Path("benchmarks/results")
case_path = root / "optimization-continuation/closure-seasonal-aligned-current/result.json"
case = json.loads(case_path.read_text())
assert case["completed_case"]
output = root / "optimization-continuation/closure-seasonal-aligned-verification.json"
assert not output.exists()
started = time.perf_counter()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


original = verify_aligned_seasonal_closure(root, case_path.resolve())
assert original["valid"], original
damages = (
    "running",
    "missing_check",
    "numerical_failure",
    "false_green",
    "scientific_false_green",
    "configuration",
    "period",
    "coarse_grid",
    "fine_grid",
    "source_missing",
    "source_archive",
    "producer_hash",
    "runtime",
    "derivative",
    "derivative_scales",
    "taylor",
    "operator_holdout",
    "missing_relaxation",
    "relaxed_state_gate",
    "initial_hash",
    "input_snapshot",
    "state_snapshot",
    "geometry",
    "missing_selected_branch",
    "sensitivity",
    "solver",
    "provider_failure",
    "provider_residual",
    "eigenpair_arrays",
)
report = dict(
    status="running",
    producer=reference(Path(__file__)),
    parent=reference(case_path),
    provenance=collect(
        dict(setup="seasonal_evidence_verification", device="cpu"),
        source_directory=output.parent / (output.stem + "-sources"),
    ),
    original=original,
    damaged_copies=[],
    scope="Original 37-check seasonal program, aligned physical faces, "
    "source/archive/runtime lineage, independent fine state and native spectrum/sensitivity gates. "
    "Scientific failures must match the unchanged numerical criteria; modified evidence is never accepted.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
with TemporaryDirectory(prefix="veros-seasonal-evidence-") as temporary:
    folder = Path(temporary)
    for damage in damages:
        candidate = copy.deepcopy(case)
        path = folder / (damage + ".json")
        if damage == "running":
            candidate.update(status="running", completed_case=False)
        elif damage == "missing_check":
            candidate["checks"].pop(6)
        elif damage == "numerical_failure":
            candidate["checks"][3]["passed"] = False
        elif damage == "false_green":
            candidate["status"] = "passed"
        elif damage == "scientific_false_green":
            candidate["status"] = "passed"
            for item in candidate["checks"]:
                item["passed"] = True
        elif damage == "configuration":
            candidate["config"]["setup"] = "global_4deg"
        elif damage == "period":
            candidate["metrics"]["period_days"] = 30
        elif damage in ("coarse_grid", "fine_grid"):
            target = (
                candidate["metrics"]["model_settings"]
                if damage == "coarse_grid"
                else (candidate["metrics"]["refined_reference"]["native_fine_settings"])
            )
            target["nx"] //= 2
        elif damage == "source_missing":
            candidate["provenance"]["source_sha256"].pop("veros/ocean_response.py")
        elif damage == "source_archive":
            target = folder / "source.zip"
            with zipfile.ZipFile(candidate["provenance"]["source_snapshot"]) as before, zipfile.ZipFile(
                target, "w"
            ) as after:
                for name in before.namelist():
                    raw = before.read(name)
                    after.writestr(name, raw + b"\n" if name == "veros/ocean_response.py" else raw)
            candidate["provenance"]["source_snapshot"] = str(target)
        elif damage == "producer_hash":
            candidate["producer"]["sha256"] = "changed"
        elif damage == "runtime":
            candidate["provenance"]["runtime"]["float_type"] = "float32"
        elif damage == "derivative":
            candidate["metrics"]["gradient_audits"][0]["derivative"] += 1000
        elif damage == "derivative_scales":
            candidate["metrics"]["gradient_audits"][0]["samples"][0]["epsilon"] = 0.02
        elif damage == "taylor":
            audit = candidate["metrics"]["gradient_audits"][0]
            for sample in audit["samples"]:
                sample["plus"] = audit["value"] + sample["epsilon"] * (audit["derivative"] + 1)
                sample["minus"] = sample["plus"] - 2 * sample["epsilon"] * audit["derivative"]
        elif damage == "operator_holdout":
            candidate["provider_audits"][0]["holdouts"][0]["relative_error"] = 1e-2
        elif damage == "missing_relaxation":
            candidate["fine_state_relaxations"] = []
        elif damage == "relaxed_state_gate":
            candidate["fine_state_relaxations"][0]["original_gate"] = 1e-8
        elif damage == "initial_hash":
            candidate["fine_state_relaxations"][0]["initial_state_sha256"] = "changed"
        elif damage in ("input_snapshot", "state_snapshot"):
            audit = candidate["fine_state_relaxations"][0]
            with np.load(audit["snapshot"]["path"]) as data:
                arrays = {name: data[name] for name in data.files}
            arrays["inputs" if damage == "input_snapshot" else "state"][0] += 1e-5
            target = folder / (damage + ".npz")
            np.savez_compressed(target, **arrays)
            audit["snapshot"] = reference(target)
        elif damage == "geometry":
            metadata = candidate["metrics"]["refined_reference"]
            with np.load(metadata["dataset"]) as data:
                arrays = {name: data[name] for name in data.files}
            arrays["fine_xu"] += 10000
            target = folder / "geometry.npz"
            np.savez_compressed(target, **arrays)
            metadata.update(dataset=str(target), sha256=reference(target)["sha256"])
        elif damage == "missing_selected_branch":
            candidate["metrics"]["adjusted_state_audits"].pop()
        elif damage == "sensitivity":
            candidate["metrics"]["refined_reference"]["adjusted_responses"][0]["sensitivity_residual"] = 1e-2
        elif damage == "solver":
            candidate["metrics"]["closure_optimizer"]["projected_gradient_norm"] = 1e-2
        elif damage in ("provider_failure", "provider_residual", "eigenpair_arrays"):
            provider = json.loads(Path(candidate["parent"]["path"]).read_text())
            if damage == "provider_failure":
                provider["stability_verified"] = False
            elif damage == "provider_residual":
                provider["independent_checks"][0]["residual"] = 1e-2
            else:
                with np.load(provider["eigenpair_snapshot"]["path"]) as data:
                    arrays = {name: data[name] for name in data.files}
                arrays["values"][0] = np.nan
                target = folder / "eigenpairs.npz"
                np.savez_compressed(target, **arrays)
                provider["eigenpair_snapshot"] = reference(target)
            target = folder / (damage + "-provider.json")
            write_result(target, provider)
            candidate["parent"] = reference(target)
        write_result(path, candidate)
        result = verify_aligned_seasonal_closure(root, path)
        report["damaged_copies"].append(dict(damage=damage, rejected=not result["valid"], reason=result.get("reason")))
        save()
        assert not result["valid"], damage
report.update(status="passed", scientific_failures=[item["name"] for item in case["checks"] if not item["passed"]])
save()
print(
    dict(status=report["status"], original_checks=len(case["checks"]), rejected=len(damages), seconds=report["seconds"])
)
