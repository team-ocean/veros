"""Run the recorded experiment plan serially, rereading it between stages."""

from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

import psutil

root = Path(__file__).resolve().parent
output = root / "remaining-stages.json"
plan_path = root / "remaining-stage-plan.json"
assert not output.exists()
process = psutil.Process(192590)
assert process.cmdline()[-1].endswith("public_tke_terminal_constraint_resume.py")
started = time.monotonic()
report = dict(status="waiting_for_constraint", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), prior_pid=process.pid, prior_created=process.create_time(), stages=[])


def save():
    report["seconds"] = time.monotonic()-started
    output.write_text(json.dumps(report, indent=2)+"\n")


save()
while process.is_running():
    try:
        if process.status() == psutil.STATUS_ZOMBIE:
            break
    except psutil.NoSuchProcess:
        break
    time.sleep(20)
while True:
    contents = plan_path.read_bytes()
    completed = {row["producer"] for row in report["stages"]}
    pending = [row for row in json.loads(contents) if row["producer"] not in completed]
    if not pending:
        break
    row = dict(pending[0], status="running", plan_sha256=hashlib.sha256(contents).hexdigest())
    report["status"] = "running"
    report["stages"].append(row)
    save()
    guard = root / (row["producer"].replace("_", "-")+"-guard.json")
    assert not guard.exists()
    result = subprocess.run([sys.executable, str(root/"forward_guard.py"), str(root/(row["producer"]+".py")), str(guard), str(row["timeout"]), str(row["memory"])])
    row.update(status="returned", returncode=result.returncode, guard=str(guard), guard_sha256=hashlib.sha256(guard.read_bytes()).hexdigest())
    save()
report["status"] = "returned"
save()
