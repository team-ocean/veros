"""Revalidate the bounded plan baseline without repeating ocean campaigns."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import psutil

from benchmarks.ad_demos.baseline import guarded


root = Path(__file__).resolve().parent
output = root / "plan-baseline-revalidation-v2"
output.mkdir(exist_ok=False)


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write(name, value):
    (output / name).write_text(json.dumps(value, indent=2) + "\n")


specification = dict(
    hypothesis="Current numerical sources retain the accepted native workaround and bounded research decisions.",
    discriminating_outcomes="Any changed numerical dependency, failed regression, damaged linked report, or resource stop leaves revalidation incomplete.",
    prior_evidence=ref(root / "bounded-plan-completion-audit.json"),
    prior_sandbox_attempt=dict(exit_code=143, completed_suite=False, numerical_result_available=False),
    prior_test_failure=ref(root / "plan-baseline-revalidation/support.json"),
    criteria="Unchanged test assertions, independent dense-column native oracle, and every paper-linked report hash. No new fits or ocean campaigns.",
    budget=dict(per_suite_seconds=600, process_memory_mib=4000, reserve_mib=1500,
                admission_available_mib=5500, minimum_free_gpu_mib=5000),
    prior_measured_native_seconds=193.24,
    stopping_rule="Run serially. Stop on changed evidence, failed assertion or resource guard. Preserve all earlier results.",
    producer=ref(__file__),
)
write("specification.json", specification)
(output / "producer.py").write_bytes(Path(__file__).read_bytes())
(output / "ad_baseline_test.py").write_bytes(Path("test/ad_baseline_test.py").read_bytes())
assert psutil.virtual_memory().available / 2**20 >= 5500
free_gpu = int(subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
).strip())
assert free_gpu >= 5000
jobs = []
for process in psutil.process_iter(["pid", "name", "cmdline"]):
    if process.pid == os.getpid() or "python" not in (process.info["name"] or "").lower():
        continue
    command = process.info["cmdline"] or []
    if any("benchmarks.ad_demos" in part or part.endswith("_gpu.py") for part in command):
        jobs.append(dict(pid=process.pid, command=command))
write("admission.json", dict(available_host_mib=psutil.virtual_memory().available / 2**20,
                             free_gpu_mib=free_gpu, overlapping_jobs=jobs))
assert not jobs, jobs

index_path = Path("doc/paper/veros-experiment-evidence.json")
index = json.loads(index_path.read_text())
references = list(index["supporting_json_evidence"])
for case in index["cases"]:
    references.extend([case["selected_primary_report"], *case["linked_per_cell_json_evidence"]])
for item in references:
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
completion_path = root / "bounded-plan-completion-audit.json"
completion = json.loads(completion_path.read_text())
assert ref(completion["completion_criteria"]["path"])["sha256"] == completion["completion_criteria"]["sha256"]
for commitment in completion["commitments"]:
    for item in commitment["evidence"]:
        assert ref(item["path"])["sha256"] == item["sha256"], item["path"]

os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
os.environ.update(
    PYTHONPATH=str(Path.cwd()), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
    MALLOC_ARENA_MAX="2", MALLOC_TRIM_THRESHOLD_="65536", JAX_PLATFORMS="cpu",
    VEROS_USE_SPECIAL_TDMA="1",
)
suites = [
    ("support", ["test/ad_baseline_test.py", "test/ad_provenance_test.py", "test/ad_triage_test.py",
                 "test/fixed_grid_test.py", "test/passage_response_test.py"]),
    ("checkpoint", ["test/checkpointing_test.py", "-k", "not veros_checkpointed_gradient and not long_mixed_replay"]),
    ("native", ["test/native_reverse_regression_test.py", "--basetemp", str(output / "native-artifacts")]),
]
reports = []
for name, selection in suites:
    os.environ["VEROS_RUN_GLOBAL_NATIVE_REVERSE"] = "1" if name == "native" else "0"
    destination = output / (name + ".json")
    report = guarded(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:pytest_forked", "--backend", "jax", *selection],
        destination, timeout=600, memory_mib=4000, reserve_mib=1500,
    )
    reports.append(dict(suite=name, report=ref(destination), result=report))
    print(name, json.dumps(report), flush=True)
    assert report.get("status") not in ("resource_stop", "error"), report
    assert report.get("returncode", 0) == 0, report
result = dict(
    status="passed", producer=ref(__file__), specification=ref(output / "specification.json"),
    parents=[ref(completion_path), ref(index_path)], suites=reports,
    paper_linked_report_hashes_verified=len(references), original_matrix_classifications_unchanged=True,
    scope="Current-source regression and immutable-evidence revalidation. The native test executes one ordinary and one checkpoint step with the accepted reverse option. Historical campaign failures and unsupported capabilities remain unchanged.",
)
write("result.json", result)
print(json.dumps(dict(status="passed", report=str(output / "result.json"))), flush=True)
