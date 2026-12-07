"""Run the pending pressure and transpose probes serially after resource admission."""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

import psutil

root = Path(__file__).resolve().parent
repo = root.parents[2]
output = root / "geometry-pressure-probes-admission-oct26.json"
assert not output.exists()
jobs = [
    dict(stem="geometry-native-step-pressure-lu-reverse-admitted-gpu",
         worker="geometry_native_step_pressure_lu_reverse_admitted_gpu.py", minimum_available_mib=4000),
    dict(stem="geometry-native-step-transpose-modes-gpu",
         worker="geometry_native_step_transpose_modes_gpu.py", minimum_available_mib=5000),
]
for job in jobs:
    job.update(status="pending", child_sha256=hashlib.sha256((root / job["worker"]).read_bytes()).hexdigest())
    assert not (root / (job["stem"] + "-guard.json")).exists()
    assert not (root / job["stem"]).exists()
started = time.monotonic()
report = dict(status="waiting_for_resources", pid=os.getpid(), jobs=jobs, timeout_seconds=600,
              process_memory_mib=4000, available_reserve_mib=1500, maximum_admission_wait_seconds=21600,
              producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              scope="One serial queue replaces the earlier three-mode admission queue. Prioritize the "
                    "independent pressure-oracle checkpoint reverse. Admit each child only with sufficient "
                    "available host memory and no numerical GPU job. Permit the desktop portal at <=64 MiB. "
                    "Preserve numerical gates and all prior failed attempts; modify no unrelated process.")


def save():
    report["seconds"] = time.monotonic() - started
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output)


save()
for job in jobs:
    guard_path = root / (job["stem"] + "-guard.json")
    result_path = root / job["stem"] / "result.json"
    while time.monotonic() - started < report["maximum_admission_wait_seconds"]:
        if guard_path.exists() or result_path.parent.exists():
            job["status"] = "child_already_present"
            save()
            break
        available = psutil.virtual_memory().available / 2**20
        report.update(status="waiting_for_resources", current_job=job["stem"], available_mib=available,
                      gpu_checked=False)
        job["status"] = "waiting_for_resources"
        if available >= job["minimum_available_mib"]:
            gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True)
            blocked, display = [], []
            for line in gpu.stdout.splitlines():
                fields = [field.strip() for field in line.split(",")]
                try:
                    pid, name, memory = int(fields[0]), fields[1], float(fields[2])
                except (ValueError, IndexError):
                    blocked.append(dict(unparsed=line))
                    continue
                record = dict(pid=pid, name=name, memory_mib=memory)
                (display if name == "/usr/libexec/xdg-desktop-portal-gnome" and memory <= 64 else blocked).append(record)
            report.update(gpu_checked=True, gpu_returncode=gpu.returncode,
                          blocked_gpu_jobs=blocked, display_contexts=display)
            if gpu.returncode == 0 and not blocked:
                producer = root / job["worker"]
                assert hashlib.sha256(producer.read_bytes()).hexdigest() == job["child_sha256"]
                report["status"] = job["status"] = "running"
                save()
                child = subprocess.run([sys.executable, str(root / "forward_guard.py"), str(producer),
                                        str(guard_path), "600", "4000"], cwd=repo,
                                       env=dict(os.environ, PYTHONPATH=str(repo)))
                job.update(status="returned", child_returncode=child.returncode)
                if guard_path.exists():
                    job["guard"] = dict(path=str(guard_path), sha256=hashlib.sha256(guard_path.read_bytes()).hexdigest())
                if result_path.exists():
                    job["numerical_status"] = json.loads(result_path.read_text()).get("status")
                save()
                break
        save()
        time.sleep(15)
    else:
        report["status"] = "admission_timeout"
        save()
        break
else:
    report["status"] = "returned"
    save()
