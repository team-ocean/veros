"""Continue the verified current-source GPU response with original tolerances."""

from pathlib import Path
import hashlib
import json
import sys

root = Path(__file__).resolve().parent
parent = root / "consistent-tke-current-annual-gpu/result.json"
annual = json.loads(parent.read_text())
assert annual["status"] == "completed" and annual["measurements"][-1]["step"] == 360
for name in ("heat", "amoc"):
    assert sum(row["passed"] for row in annual["terminal_products"][name]["finite_differences"]) >= 2
current_parent = Path(annual["physics_parent"]["path"])
assert hashlib.sha256(current_parent.read_bytes()).hexdigest() == annual["physics_parent"]["sha256"]
physics = current_parent.parent / "physics"
source = root / "tke_surface_constraint_long.py"
program = source.read_text()
changes = {
    'parent = root / "tke-surface-constraint-annual/result.json"': 'parent = root / "consistent-tke-current-annual-gpu/result.json"',
    'pilot_path = root / "tke-surface-constraint-pilot/result.json"': 'pilot_path = root / "consistent-tke-current-energy/result.json"',
    'directory = root / "tke-surface-constraint-long"': 'directory = root / "consistent-tke-current-long-gpu"',
    'configure("cpu")': 'configure("gpu")',
    "Frozen experimental surface constraint, continuing the complete one-year CPU state and ": "Current-source continuous-allocation/damping prototype, continuing the complete one-year GPU state and ",
}
for old, new in changes.items():
    assert program.count(old) == 1, old
    program = program.replace(old, new)
marker = "    def checkpoint(step):"
assert program.count(marker) == 1
program = program.replace(
    marker,
    """
    # Keep one passing boundary in memory; serialize it only if a later gate fails.
    previous_pass = (360, base, parameters, tangent, list(pairs))

    def save_previous_pass():
        day, carry_base, carry_params, carry_tangent, carry_pairs = previous_pass
        report['prior_pass_snapshots']=[]
        states=[('base',carry_base,carry_params,carry_tangent)]
        for index,(_,plus,pp,minus,pm) in enumerate(carry_pairs):
            states.extend(((f'plus-{index}',plus,pp,None),(f'minus-{index}',minus,pm,None)))
        for label,carry,params,derivative in states:
            path=directory/f'prior-pass-{day}-{label}.npz'
            arrays={name:np.asarray(value) for name,value in carry.variables.items()}
            arrays.update(failure_code=np.asarray(carry.failure_code),failed_iteration=np.asarray(carry.failed_iteration))
            arrays.update({'parameter_'+name:np.asarray(value) for name,value in params.items() if value is not None})
            if derivative is not None:
                arrays.update({'tangent_'+name:np.asarray(value) for name,value in derivative.variables.items() if value.dtype!=jax.dtypes.float0})
            np.savez_compressed(path,**arrays)
            report['prior_pass_snapshots'].append(dict(step=day,case=label,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))

""" + marker,
)
marker = '            row["finite_differences"].append(sample)'
assert program.count(marker) == 1
program = program.replace(
    marker,
    """
            sample['fields']={}
            for field,mask_name in [('temp','maskT'),('salt','maskT'),('tke','maskW'),('eke','maskW')]:
                wet=np.asarray(getattr(base.variables,mask_name)[2:-2,2:-2])>0
                ad=np.asarray(getattr(tangent.variables,field)[2:-2,2:-2,:,base.variables.tau])
                fd=np.asarray((getattr(plus.variables,field)[2:-2,2:-2,:,plus.variables.tau]-getattr(minus.variables,field)[2:-2,2:-2,:,minus.variables.tau])/(2*epsilon))
                delta=fd-ad
                location=np.unravel_index(np.argmax(abs(delta)*wet),delta.shape)
                sample['fields'][field]=dict(tangent_norm=float(np.linalg.norm(ad[wet])),secant_norm=float(np.linalg.norm(fd[wet])),
                    relative_error=float(np.linalg.norm(delta[wet])/max(np.linalg.norm(ad[wet]),1e-30)),worst_interior_index=list(map(int,location)))
""" + marker,
)
marker = '        report["measurements"].append(row)'
assert program.count(marker) == 1
program = program.replace(marker, '        row["elapsed_seconds"]=time.perf_counter()-started\n' + marker)
marker = """        if failed:
            report.update(status="stopped_derivative_gate", stop_day=step)
            break"""
assert program.count(marker) == 1
program = program.replace(
    marker,
    """        if failed:
            save_previous_pass()
            report.update(status="stopped_derivative_gate", stop_day=step)
            break
        previous_pass=(step,base,parameters,tangent,list(pairs))""",
)
program = """import os
os.environ.update(JAX_PLATFORMS="cuda,cpu",XLA_PYTHON_CLIENT_PREALLOCATE="false",JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
""" + program
generated = root / "consistent_tke_current_long_gpu_program.py"
assert not generated.exists()
generated.write_text(program)
sys.path.insert(0, str(physics))
exec(compile(program, str(generated), "exec"), dict(__file__=str(generated), __name__="__main__"))
