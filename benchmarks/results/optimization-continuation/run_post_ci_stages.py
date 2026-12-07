"""Admit serial numerical stages only when shared host resources are available."""

from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

import psutil

root = Path(__file__).resolve().parent
output = root / "post-ci-stages.json"
assert not output.exists()
assert json.loads((root / "remaining-stages.json").read_text())["status"] == "returned"
started = time.monotonic()
report = dict(status="waiting_for_resources", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), stages=[], scope="Run the remaining required heat stage after production transfer verification, with small saved-state numerical/resource probes first. Preserve the numerical workers and thresholds. Wait for shared-memory headroom and an idle CUDA compute queue; do not interrupt unrelated CI jobs.")
plan = [
    ("gpu_default_allocator_limit", "gpu-default-allocator-limit.json", 90, 1500, 3000),
    ("checkpoint_bulk_production_verification_focused", "checkpoint-bulk-production-verification-focused/result.json", 600, 2500, 5000),
    ("global_equilibrium_saved_product_audit_gpu", "global-equilibrium-saved-product-audit-gpu/result.json", 240, 5000, 6500),
    ("global_fine_checkpoint_vjp_gpu_expanded_allocator", "global-fine-checkpoint-vjp-gpu-expanded-allocator/result.json", 600, 11000, 8500),
    ("public_tke_terminal_heat_optimization", "public-tke-terminal-heat-optimization/result.json", 14400, 10000, 10500),
]


def save():
    report["seconds"] = time.monotonic()-started
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2)+"\n")
    temporary.replace(output)


save()
for producer, result_path, timeout, memory, admission in plan:
    row = dict(producer=producer, result_path=result_path, timeout=timeout, memory=memory, minimum_available_mib=admission, status="waiting_for_resources")
    report["stages"].append(row)
    report["status"] = "waiting_for_resources"
    save()
    while True:
        available = psutil.virtual_memory().available / 2**20
        gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], capture_output=True, text=True)
        row["available_memory_mib"] = available
        row["cuda_compute_pids"] = gpu.stdout.strip().splitlines()
        save()
        if available >= admission and gpu.returncode == 0 and not gpu.stdout.strip():
            break
        time.sleep(10)
    row["status"] = report["status"] = "running"
    save()
    guard_path = root / (producer.replace("_", "-")+"-guard.json")
    assert not guard_path.exists()
    result = subprocess.run([sys.executable, str(root/"forward_guard.py"), str(root/(producer+".py")), str(guard_path), str(timeout), str(memory)])
    row.update(status="returned", returncode=result.returncode, guard=dict(path=str(guard_path), sha256=hashlib.sha256(guard_path.read_bytes()).hexdigest()))
    if (root/result_path).exists():
        row["numerical_status"] = json.loads((root/result_path).read_text()).get("status")
    save()
    if producer == "checkpoint_bulk_production_verification_focused" and row.get("numerical_status") != "passed":
        report["status"] = "prerequisite_failed"
        save()
        raise SystemExit("Do not start dependent heat optimization without transfer verification")
report["status"] = "returned"
save()
