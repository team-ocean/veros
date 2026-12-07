"""Freeze the pressure oracle and verify native matrix/AD behavior first."""

from pathlib import Path
import hashlib
import json
import shutil
import sys

root = Path(__file__).resolve().parent
parent = root / "pressure-failure-step-replay/result.json"
proof = json.loads(parent.read_text())
assert proof["status"] == "passed"
directory = root / "pressure-lu-oracle"
assert not directory.exists()
directory.mkdir()
physics = directory / "physics"
shutil.copytree(parent.parent / "physics", physics, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
for name, digest in proof["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
helper = root / "pressure_lu_oracle.py"
(physics / "veros/core/pressure_lu_oracle.py").write_bytes(helper.read_bytes())
solver = physics / "veros/core/external/solvers/scipy_jax.py"
program = solver.read_text()
marker = "        self._coefficients = (matrix_diags, offsets, boundary_mask, rhs_scale)"
assert program.count(marker) == 1
program = program.replace(marker, marker + "\n        from veros.core.pressure_lu_oracle import build\n        oracle_solve, oracle_transpose = build(matrix_diags, offsets)\n")
start = program.index("            def solve(operator, value):")
end = program.index("            scaled_rhs = rhs * rhs_scale", start)
program = program[:start] + program[end:]
marker = "solve=solve, transpose_solve=solve"
assert program.count(marker) == 1
program = program.replace(marker, "solve=oracle_solve, transpose_solve=oracle_transpose")
solver.write_text(program)
compile(program, str(solver), "exec")
manifest = dict(
    status="frozen", parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    helper=dict(path=str(helper), sha256=hashlib.sha256(helper.read_bytes()).hexdigest()),
    adopted=False,
    scope="Serial fixed-matrix LU oracle using pure callbacks for solves and explicit transpose "
    "callbacks inside custom_linear_solve. Same native matvec and final residual gate. Fixed "
    "geometry only; no MPI, dynamic coefficient, grouped batching or production acceptance claim.",
)
(directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
sys.path.insert(0, str(physics))
source = root / "pressure_failure_native_verification.py"
program = source.read_text().replace('"pressure-failure-native-" + device', '"pressure-lu-oracle-native-" + device')
program = program.replace("No ocean trajectory claim.", "No ocean trajectory claim. Fixed-matrix sparse-LU oracle, not adopted.")
generated = root / "pressure_lu_oracle_native_program.py"
assert not generated.exists()
generated.write_text(program)
exec(compile(program, str(generated), "exec"), dict(__file__=str(generated), __name__="__main__"))
