"""Localize the new derivative failure within its saved last-passing segment."""

from pathlib import Path
import sys

root = Path(__file__).resolve().parent
source = root / "tke_surface_constraint_column_growth.py"
program = source.read_text()
replacements = {
    'parent = root / "tke-surface-constraint-annual/result.json"':
        'parent = root / "consistent-tke-pressure-fixed-long-gpu/result.json"',
    'assert annual["status"] == "completed"': 'assert annual["status"] == "stopped_derivative_gate" and annual["stop_day"] == 960',
    'pilot_path = root / "tke-surface-constraint-pilot/result.json"':
        'pilot_path = root / "pressure-failure-step-replay/result.json"',
    'directory = root / "tke-surface-constraint-column-growth"':
        'directory = root / "consistent-tke-pressure-fixed-column-growth"',
    'configure("cpu")': 'configure("gpu")',
    'steps=1080': 'steps=960',
    'annual["state_snapshots"] if row["step"] == 360': 'annual["prior_pass_snapshots"] if row["step"] == 840',
    'annual["measurements"][-1][name + "_value"]':
        'next(row for row in annual["measurements"] if row["step"] == 840)[name + "_value"]',
    'annual["measurements"][-1][name + "_jvp"]':
        'next(row for row in annual["measurements"] if row["step"] == 840)[name + "_jvp"]',
    'range(361, 1081)': 'range(841, 961)',
    'step == 1080': 'step == 960',
    'From day 360': 'From day 840',
    'or day 1080': 'or day 960',
    'Frozen unadopted surface-constraint physics, exact complete year-one restart and smallest ':
        'Frozen coupled-TKE prototype with corrected pressure fallback, exact last-passing day-840 restart and smallest ',
}
for old, new in replacements.items():
    assert program.count(old) == 1, old
    program = program.replace(old, new)
program = '''import os
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
''' + program
generated = root / "consistent_tke_pressure_fixed_column_growth_program.py"
assert not generated.exists()
generated.write_text(program)
compile(program, str(generated), "exec")
exec(compile(program, str(generated), "exec"), dict(__file__=str(generated), __name__="__main__"))
