"""Run a staged one-year diagnostic before considering a ten-year experiment."""

from pathlib import Path
import hashlib
import json
import sys

root = Path(__file__).resolve().parent
parent = root / "tke-surface-constraint-frontier/products.json"
frontier = json.loads(parent.read_text())
assert frontier["status"] == "measured" and len(frontier["measurements"]) == 30
assert "trigger_day" not in frontier
pilot_path = Path(frontier["physics_parent"]["path"])
assert hashlib.sha256(pilot_path.read_bytes()).hexdigest() == frontier["physics_parent"]["sha256"]
pilot = json.loads(pilot_path.read_text())
physics = pilot_path.parent / "physics"
for name, digest in pilot["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
directory = root / "tke-surface-constraint-annual"
assert not directory.exists()
directory.mkdir()
source = Path("benchmarks/results/optimization-m1/derivative-path/native-long-gpu-probe.py")
program = source.read_text()
changes = {
    'configure("gpu")': 'configure("cpu")',
    "variant = 'native-gpu'": "variant = 'surface-constraint-annual'",
    "steps=3600,spinup_steps=360": "steps=360,spinup_steps=360",
    "device='gpu'": "device='cpu'",
    "root=Path('benchmarks/results/optimization-m1/derivative-path')": "root=Path(" + repr(str(directory)) + ")",
    "path=root/'long-native-gpu.json'": "path=root/'result.json'",
    "probe_source_snapshot=str(root/'native-long-gpu-probe.py')": "probe_source_snapshot=str(Path(__file__).resolve())",
    "snapshot=root/'native-prepared-initial.npz'": "snapshot=Path('benchmarks/results/optimization-m1/derivative-path/native-prepared-initial.npz')",
    "for step in range(1,3601)": "for step in range(1,361)",
    "epsilons=(1e-5,3e-6,1e-6,3e-7)": "epsilons=(1e-5,3e-6,1e-6)",
    "(1200,2400,3600)": "(120,240,360)",
    "for the native GPU response.": "for the frozen experimental CPU surface-constraint response.",
}
for old, new in changes.items():
    assert program.count(old) == (2 if old == "(1200,2400,3600)" else 1), old
    program = program.replace(old, new)
reference = dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
marker = "report=dict(status='running',config=config,"
assert program.count(marker) == 1
program = program.replace(
    marker,
    "report=dict(status='running',config=config,physics_parent="
    + repr(reference)
    + ",adopted=False,scope='One-year frozen experimental physics diagnostic; "
    "not ten-year acceptance. Stop at day 120/240 if fewer than two original-tolerance "
    "scalar finite differences match.',",
)
marker = " report['measurements'].append(row);save();print(variant,step,row['heat_jvp'],[r['heat'] for r in row['finite_differences']],flush=True)"
assert program.count(marker) == 1
program = program.replace(
    marker,
    marker + """
 if step in (120,240):
  matched={name:sum(bool(np.isclose(r[name],row[name+'_jvp'],rtol=2e-3,atol=1e-8)) for r in row['finite_differences']) for name in ('heat','amoc')}
  if min(matched.values())<2:
   report.update(status='stopped_derivative_gate',stop_day=step,matching_finite_differences=matched);save();raise SystemExit(0)
""",
)
generated = root / "tke_surface_constraint_annual_program.py"
assert not generated.exists()
generated.write_text(program)
sys.path.insert(0, str(physics))
exec(compile(program, str(generated), "exec"), dict(__file__=str(generated), __name__="__main__"))
