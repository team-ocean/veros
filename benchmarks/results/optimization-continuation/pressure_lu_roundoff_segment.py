"""Compare fixed-control ULP responses using the verified pressure LU oracle."""

from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
proof_path = root / "pressure-lu-oracle-native-gpu/result.json"
proof = json.loads(proof_path.read_text())
assert proof["status"] == "passed"
source = root / "consistent_tke_roundoff_segment_probe.py"
program = source.read_text()
old = 'physics = Path(annual["physics_parent"]["path"]).parent / "physics"'
assert program.count(old) == 1
program = program.replace(old, 'oracle_proof = json.loads((root / "pressure-lu-oracle-native-gpu/result.json").read_text())\n'
                          'physics = root / "pressure-lu-oracle/physics"')
old = 'prior["provenance"]["source_sha256"].items()'
assert program.count(old) == 1
program = program.replace(old, 'oracle_proof["provenance"]["source_sha256"].items()')
old = 'directory = root / "consistent-tke-roundoff-segment-probe"'
assert program.count(old) == 1
program = program.replace(old, 'directory = root / "pressure-lu-roundoff-segment"')
old = '    new_ad_trajectories=0, adopted=False,'
assert program.count(old) == 1
program = program.replace(old, old + '\n    precision_oracle=' + repr(dict(path=str(proof_path), sha256=hashlib.sha256(proof_path.read_bytes()).hexdigest())) + ',')
old = '    for label in variants:'
assert program.count(old) == 1
program = program.replace(old, '    repeat_fields = {}\n' + old)
old = '        snapshot = directory / (label + ".npz")'
assert program.count(old) == 1
program = program.replace(old, '''        for name in ("heat", "amoc"):
            repeated = report["measurements"][0][name] if report["measurements"] else row[name]
            row[name + "_difference_from_same_solver_repeat"] = row[name] - repeated
        for name in ("temp", "salt", "tke", "eke"):
            actual = np.asarray(getattr(carry.variables, name)[2:-2, 2:-2, :, carry.variables.tau])
            if label == "repeat":
                repeat_fields[name] = actual.copy()
            row["fields"][name]["difference_from_same_solver_repeat_norm"] = float(np.linalg.norm(actual-repeat_fields[name]))
''' + old)
program = program.replace(
    '"direction. No stochastic-noise estimate, control derivative or impossibility certificate.",',
    '"direction. Verified fixed-matrix sparse-LU pressure oracle; report differences from its own "\n'
    '    "repeat as well as the original native solver. No stochastic-noise estimate, control "\n'
    '    "derivative or impossibility certificate.",',
)
generated = root / "pressure_lu_roundoff_segment_program.py"
assert not generated.exists()
generated.write_text(program)
exec(compile(program, str(generated), "exec"), dict(__file__=str(generated), __name__="__main__"))
