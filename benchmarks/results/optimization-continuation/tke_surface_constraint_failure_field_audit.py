"""Apply the independent field audit to the saved derivative-gate failure."""

from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
verification = json.loads((root / "tke-surface-constraint-field-audit.json").read_text())
source = Path(verification["producer"]["path"])
assert hashlib.sha256(source.read_bytes()).hexdigest() == verification["producer"]["sha256"]
program = source.read_text()
changes = {
    'output = root / "tke-surface-constraint-field-audit.json"': 'output = root / "tke-surface-constraint-failure-field-audit.json"',
    'parent = root / "tke-surface-constraint-annual/result.json"': 'parent = root / "tke-surface-constraint-long/result.json"',
    'assert prior["status"] == "completed"': 'assert prior["status"] == "stopped_derivative_gate" and prior["stop_day"] == 1080',
    "for step in (120, 240, 360):": "for step in (1080,):",
    'scope="Independent full-field secants at complete experimental restarts. Passing scalar products "': 'scope="Independent full-field secants at the saved day-1080 scalar gate failure. Passing earlier scalar products "',
}
for old, new in changes.items():
    assert program.count(old) == 1, old
    program = program.replace(old, new)
generated = root / "tke_surface_constraint_failure_field_program.py"
assert not generated.exists()
generated.write_text(program)
exec(compile(program, str(generated), "exec"), dict(__file__=str(generated), __name__="__main__"))
