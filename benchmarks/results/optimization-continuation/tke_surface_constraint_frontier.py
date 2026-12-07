"""Reuse the original daily field audit on the frozen surface-constraint pilot."""

from pathlib import Path
import hashlib
import json
import sys

root = Path(__file__).resolve().parent
parent = root / "tke-surface-constraint-pilot/result.json"
pilot = json.loads(parent.read_text())
assert pilot["status"] == "passed" and pilot["adopted"] is False
physics = parent.parent / "physics"
for name, digest in pilot["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
prior = json.loads((root / "early-field-frontier/products.json").read_text())
source = Path(prior["probe_source_snapshot"])
assert hashlib.sha256(source.read_bytes()).hexdigest() == prior["probe_source_sha256"]
program = source.read_text()
changes = {
    "root=Path(__file__).parent/'early-field-frontier'": "root=Path(__file__).parent/'tke-surface-constraint-frontier'",
    "range(1,121)": "range(1,31)",
    "or day 120.": "or day 30.",
    "No full-ten-year or causal attribution claim.": "Frozen experimental implicit surface constraint; not adopted. No full-ten-year claim.",
}
for old, new in changes.items():
    assert program.count(old) == 1, old
    program = program.replace(old, new)
reference = dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
marker = "report=dict(status='running',config=config,"
assert program.count(marker) == 1
program = program.replace(marker, "report=dict(status='running',config=config,physics_parent=" + repr(reference) + ",")
generated = root / "tke_surface_constraint_frontier_program.py"
assert not generated.exists()
generated.write_text(program)
sys.path.insert(0, str(physics))
exec(compile(program, str(generated), "exec"), dict(__file__=str(generated), __name__="__main__"))
