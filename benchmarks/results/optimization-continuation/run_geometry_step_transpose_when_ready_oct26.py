"""Admit one bounded transpose probe after shared-host resources recover."""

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
producer = root / "geometry_native_step_transpose_modes_gpu.py"
guard_path = root / "geometry-native-step-transpose-modes-gpu-guard.json"
result_path = root / "geometry-native-step-transpose-modes-gpu/result.json"
output = root / "geometry-step-transpose-admission-oct26.json"
assert not output.exists() and not guard_path.exists() and not result_path.parent.exists()
digest = hashlib.sha256(producer.read_bytes()).hexdigest()
started = time.monotonic()
report = dict(status="waiting_for_resources", pid=os.getpid(),
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    child=dict(path=str(producer), sha256=digest), minimum_available_mib=5000,
    timeout_seconds=600, process_memory_mib=4000, available_reserve_mib=1500,
    maximum_admission_wait_seconds=21600, permitted_display_context="/usr/libexec/xdg-desktop-portal-gnome",
    scope="Wait for shared-host memory and absence of numerical GPU jobs, then run exactly one prepared "
          "bounded probe. Permit only the identified desktop portal context at no more than 64 MiB. "
          "Do not terminate or modify any unrelated process. Numerical tolerances and the reserve are unchanged.")


def save():
    report["seconds"] = time.monotonic() - started
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output)


save()
while time.monotonic() - started < report["maximum_admission_wait_seconds"]:
    if guard_path.exists() or result_path.parent.exists():
        report["status"] = "child_already_present"
        save()
        break
    available = psutil.virtual_memory().available / 2**20
    report.update(available_mib=available, gpu_checked=False)
    if available >= report["minimum_available_mib"]:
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
            (display if name == report["permitted_display_context"] and memory <= 64 else blocked).append(record)
        report.update(gpu_checked=True, gpu_returncode=gpu.returncode, blocked_gpu_jobs=blocked, display_contexts=display)
        if gpu.returncode == 0 and not blocked:
            assert hashlib.sha256(producer.read_bytes()).hexdigest() == digest
            report["status"] = "running"
            save()
            environment = dict(os.environ, PYTHONPATH=str(repo))
            child = subprocess.run([sys.executable, str(root / "forward_guard.py"), str(producer), str(guard_path), "600", "4000"], cwd=repo, env=environment)
            report.update(status="returned", child_returncode=child.returncode)
            if guard_path.exists():
                report["guard"] = dict(path=str(guard_path), sha256=hashlib.sha256(guard_path.read_bytes()).hexdigest())
            if result_path.exists():
                report["numerical_status"] = json.loads(result_path.read_text()).get("status")
            save()
            break
    save()
    time.sleep(15)
else:
    report["status"] = "admission_timeout"
    save()
