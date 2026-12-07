"""Run the original early-field protocol on the coupled frozen prototype."""

from pathlib import Path
import hashlib
import json
import sys

root = Path(__file__).resolve().parent
parent = root / "consistent-tke-full-step/result.json"
proof = json.loads(parent.read_text())
assert proof["status"] == "passed"
stage = json.loads(Path(proof["parent"]["path"]).read_text())
assert hashlib.sha256(Path(proof["parent"]["path"]).read_bytes()).hexdigest() == proof["parent"]["sha256"]
physics = Path(stage["provenance"]["source_snapshot"]).parent.parent / "physics"
assert physics.is_dir()
for name, digest in proof["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
prior = json.loads((root / "early-field-frontier/products.json").read_text())
source = Path(prior["probe_source_snapshot"])
assert hashlib.sha256(source.read_bytes()).hexdigest() == prior["probe_source_sha256"]
program = source.read_text()
changes = {
    "root=Path(__file__).parent/'early-field-frontier'": "root=Path(__file__).parent/'consistent-tke-field-frontier'",
    "No full-ten-year or causal attribution claim.": "Frozen experimental continuous-allocation/damping model; not adopted. Historical native "
    "prepared initial carry is retained. No full-ten-year or new-model spinup acceptance.",
}
for old, new in changes.items():
    assert program.count(old) == 1, old
    program = program.replace(old, new)
reference = dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
marker = "report=dict(status='running',config=config,"
assert program.count(marker) == 1
program = program.replace(
    marker, "report=dict(status='running',config=config,adopted=False,physics_parent=" + repr(reference) + ","
)
program += """
if 'trigger_day' not in report:
    report['endpoint_snapshots']=[]
    cases=[('base',base,parameters,dc)]
    for index,(_,plus,pp,minus,pm) in enumerate(pairs):
        cases.extend(((f'plus-{index}',plus,pp,None),(f'minus-{index}',minus,pm,None)))
    for label,carry,params,derivative in cases:
        target=root/f'endpoint-120-{label}.npz'
        assert not target.exists()
        arrays={name:np.asarray(value) for name,value in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code),failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update({'parameter_'+name:np.asarray(value) for name,value in params.items() if value is not None})
        if derivative is not None:
            arrays.update({'tangent_'+name:np.asarray(value) for name,value in derivative.variables.items() if value.dtype!=jax.dtypes.float0})
        np.savez_compressed(target,**arrays)
        report['endpoint_snapshots'].append(dict(step=120,case=label,path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        save()
    report['endpoint_restart_available']=True
    save()
"""
generated = root / "consistent_tke_field_frontier_program.py"
assert not generated.exists()
generated.write_text(program)
sys.path.insert(0, str(physics))
exec(compile(program, str(generated), "exec"), dict(__file__=str(generated), __name__="__main__"))
