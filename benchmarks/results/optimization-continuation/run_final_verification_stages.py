"""Run an adaptive serial plan after shared-memory and CUDA admission checks."""

from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

import psutil

root = Path(__file__).resolve().parent
output = root / "final-verification-stages.json"
plan_path = root / "final-verification-stage-plan.json"
assert not output.exists()
assert json.loads((root / "post-ci-queue-transition.json").read_text())["numerical_workers_interrupted"] == 0
started = time.monotonic()
report = dict(status="waiting_for_resources", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), stages=[])


def save():
    report["seconds"] = time.monotonic()-started
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2)+"\n")
    temporary.replace(output)


save()
while True:
    contents = plan_path.read_bytes()
    completed = {row["producer"] for row in report["stages"]}
    pending = [row for row in json.loads(contents) if row["producer"] not in completed]
    if not pending:
        break
    row = dict(pending[0], status="waiting_for_resources", plan_sha256=hashlib.sha256(contents).hexdigest())
    report["pending"] = row
    report["status"] = "waiting_for_resources"
    save()
    while plan_path.read_bytes() == contents:
        available = psutil.virtual_memory().available / 2**20
        gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], capture_output=True, text=True)
        row.update(available_memory_mib=available, cuda_compute_pids=gpu.stdout.strip().splitlines())
        save()
        if available >= row["minimum_available_mib"] and gpu.returncode == 0 and not gpu.stdout.strip():
            break
        time.sleep(10)
    if plan_path.read_bytes() != contents:
        continue
    row["status"] = report["status"] = "running"
    report["stages"].append(row)
    report.pop("pending")
    save()
    guard = root / (row["producer"].replace("_", "-")+"-guard.json")
    assert not guard.exists()
    result = subprocess.run([sys.executable, str(root/"forward_guard.py"), str(root/(row["producer"]+".py")), str(guard), str(row["timeout"]), str(row["memory"])])
    row.update(status="returned", returncode=result.returncode, guard=dict(path=str(guard), sha256=hashlib.sha256(guard.read_bytes()).hexdigest()))
    path = root / row["result_path"]
    if path.exists():
        row["numerical_status"] = json.loads(path.read_text()).get("status")
    save()
report.update(status="returned", pending=None)
save()
