"""Continue fresh pressure-corrected trajectories with recoverable failures."""

from pathlib import Path
import hashlib
import json
import sys

root = Path(__file__).resolve().parent
parent = root / "consistent-tke-pressure-fixed-annual-gpu/result.json"
annual = json.loads(parent.read_text())
assert annual["status"] == "completed" and annual["measurements"][-1]["step"] == 360
for name in ("heat", "amoc"):
    assert sum(row["passed"] for row in annual["terminal_products"][name]["finite_differences"]) >= 2
physics_parent = Path(annual["physics_parent"]["path"])
assert hashlib.sha256(physics_parent.read_bytes()).hexdigest() == annual["physics_parent"]["sha256"]
physics = physics_parent.parent / "physics"
for name, digest in annual["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
source = root / "consistent_tke_current_long_gpu_program.py"
program = source.read_text()
replacements = {
    'parent = root / "consistent-tke-current-annual-gpu/result.json"':
        'parent = root / "consistent-tke-pressure-fixed-annual-gpu/result.json"',
    'pilot_path = root / "consistent-tke-current-energy/result.json"':
        'pilot_path = root / "pressure-failure-step-replay/result.json"',
    'directory = root / "consistent-tke-current-long-gpu"':
        'directory = root / "consistent-tke-pressure-fixed-long-gpu"',
}
for old, new in replacements.items():
    assert program.count(old) == 1, old
    program = program.replace(old, new)
marker = "        pairs = updated\n        if step % 120:"
assert program.count(marker) == 1
program = program.replace(marker, """        pairs = updated
        carries = [base] + [carry for _, plus, _, minus, _ in pairs for carry in (plus, minus)]
        failure_codes = np.asarray(jnp.stack([carry.failure_code for carry in carries]))
        if np.any(failure_codes):
            report['native_failure_step'] = step
            report['native_failure_codes'] = failure_codes.tolist()
            checkpoint(step)
            save()
            ocean.prepared.check_status(carries[int(np.flatnonzero(failure_codes)[0])])
        if step % 120:""")
marker = "except Exception:\n    report.update(status=\"error\", error=traceback.format_exc())\n    save()\n    raise"
assert program.count(marker) == 1
program = program.replace(marker, """except Exception:
    error = traceback.format_exc()
    try:
        if 'previous_pass' in locals():
            save_previous_pass()
        if 'step' in locals() and not any(row['step'] == step for row in report['state_snapshots']):
            checkpoint(step)
    except Exception:
        report['failure_checkpoint_error'] = traceback.format_exc()
    report.update(status='error', error=error)
    save()
    raise""")
program = program.replace(
    "Save complete restarts on failure or years 3.33, 6.67, 10.",
    "Check native status every day; save current and last passing complete paired/tangent "
    "restarts on numerical errors as well as derivative failures, or years 3.33, 6.67, 10.",
)
generated = root / "consistent_tke_pressure_fixed_long_gpu_program.py"
assert not generated.exists()
generated.write_text(program)
compile(program, str(generated), "exec")
sys.path.insert(0, str(physics))
exec(compile(program, str(generated), "exec"), dict(__file__=str(generated), __name__="__main__"))
