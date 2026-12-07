
"""Run the two column shapes serially to release their compiled caches."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

B = Path(__file__).resolve().parent
STEM = "eos5-native-viscosity-windows-v2"
SP = B / (STEM + "-specification.json")
SPEC = json.loads(SP.read_text())
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
result = {"status": "running", "children": {}, "cases": {}}


def ref(p):
    with p.open("rb") as f:
        return {"path": str(p), "sha256": hashlib.file_digest(f, "sha256").hexdigest()}


def save():
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")


assert ref(Path(__file__)) == SPEC["producer"]
worker = Path(SPEC["worker"]["path"])
assert ref(worker) == SPEC["worker"]
result.update(producer=ref(Path(__file__)), specification=ref(SP))
save()
for side in ("west", "east"):
    q = subprocess.run([sys.executable, str(worker), side], check=False)
    artifact = OUT / side / "result.json"
    result["children"][side] = ref(artifact)
    record = json.loads(artifact.read_text())
    if q.returncode or record["status"] != "verified":
        result.update(status="failed", stage=side, failed_worker=record.get("error"))
        save()
        raise SystemExit(1)
    result["cases"].update(record["cases"])
    for counter in ("new_outer_roots", "phases", "MP_exponentials", "forward_products", "reverse_products"):
        result[counter] = result.get(counter, 0) + record[counter]
    save()
assert result["phases"] == 8 and result["new_outer_roots"] == 0
assert result["forward_products"] == result["reverse_products"] == 16
result.update(status="verified", native_subwindow_derivatives_verified=True)
save()
