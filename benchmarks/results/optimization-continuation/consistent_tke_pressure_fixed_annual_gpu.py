"""Prepare and verify a fresh year on the pressure-corrected frozen prototype."""

from pathlib import Path
import hashlib
import json
import sys
import traceback

root = Path(__file__).resolve().parent
parent = root / "pressure-failure-step-replay/result.json"
proof = json.loads(parent.read_text())
assert proof["status"] == "passed"
physics = parent.parent / "physics"
for name, digest in proof["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
directory = root / "consistent-tke-pressure-fixed-annual-gpu"
assert not directory.exists()
directory.mkdir()
source = root / "consistent_tke_current_annual_gpu_program.py"
program = source.read_text()
old_parent = json.loads((root / "consistent-tke-current-annual-gpu/result.json").read_text())["physics_parent"]
reference = dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
replacements = {
    str(root / "consistent-tke-current-annual-gpu"): str(directory),
    repr(old_parent): repr(reference),
    "consistent-current-annual-gpu": "consistent-pressure-fixed-annual-gpu",
}
for old, new in replacements.items():
    assert program.count(old) == 1, old
    program = program.replace(old, new)
marker = "Preserve original rtol=2e-3/atol=1e-8 scalar gates; this is not a full perturbation case."
program = program.replace(marker, "Only the verified pressure fallback criterion changes from the prior "
                          "prototype. Fresh preparation avoids reusing trajectories from the older solver. " + marker)
generated = root / "consistent_tke_pressure_fixed_annual_gpu_program.py"
assert not generated.exists()
generated.write_text(program)
sys.path.insert(0, str(physics))
namespace = dict(__file__=str(generated), __name__="__main__")
try:
    exec(compile(program, str(generated), "exec"), namespace)
except Exception:
    if "report" in namespace:
        namespace["report"].update(status="error", error=traceback.format_exc())
        namespace["save"]()
    raise
