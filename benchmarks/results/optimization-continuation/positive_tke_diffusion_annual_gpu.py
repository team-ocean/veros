"""Gate fresh preparation and annual responses for the new column equations."""

from pathlib import Path
import hashlib
import json
import sys
import traceback

root=Path(__file__).resolve().parent
parent=root/"positive-tke-diffusion-stage/result.json"
proof=json.loads(parent.read_text());assert proof["status"]=="passed"
local_path=root/"positive-tke-diffusion-local-ray/result.json"
local=json.loads(local_path.read_text())
assert local["status"]=="measured" and min(local["matches"].values())>=2
assert json.loads((root/"positive-tke-diffusion-full-step-gpu/result.json").read_text())["status"]=="passed"
physics=parent.parent/"physics"
for name,digest in local["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics/name).read_bytes()).hexdigest()==digest,name
directory=root/"positive-tke-diffusion-annual-gpu"
assert not directory.exists()
directory.mkdir()
source=root/"consistent_tke_current_annual_gpu_program.py"
program=source.read_text()
old_parent=json.loads((root/"consistent-tke-current-annual-gpu/result.json").read_text())["physics_parent"]
reference=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
for old,new in ((str(root/"consistent-tke-current-annual-gpu"),str(directory)),(repr(old_parent),repr(reference)),
                ("consistent-current-annual-gpu","positive-tke-diffusion-annual-gpu")):
    assert program.count(old)==1,old
    program=program.replace(old,new)
marker="Preserve original rtol=2e-3/atol=1e-8 scalar gates; this is not a full perturbation case."
program=program.replace(marker,"The implicit column diffuses only positive updated TKE. Fresh preparation "
                        "does not reuse the old-model hybrid restart. "+marker)
marker=" pairs=updated\n if step in (120,240,360):"
assert program.count(marker)==1
program=program.replace(marker,""" pairs=updated
 carries=[base]+[carry for _,plus,_,minus,_ in pairs for carry in (plus,minus)]
 codes=np.asarray(jnp.stack([carry.failure_code for carry in carries]))
 native_failure=bool(np.any(codes))
 if native_failure:
  report.update(native_failure_step=step,native_failure_codes=codes.tolist())
 if step in (120,240,360) or native_failure:""")
marker=" if step not in (1,7,30,90) and step%120:continue"
assert program.count(marker)==1
program=program.replace(marker,""" if native_failure:
  save()
  ocean.prepared.check_status(carries[int(np.flatnonzero(codes)[0])])
"""+marker)
generated=root/"positive_tke_diffusion_annual_gpu_program.py"
assert not generated.exists()
generated.write_text(program)
compile(program,str(generated),"exec")
sys.path.insert(0,str(physics))
namespace=dict(__file__=str(generated),__name__="__main__")
try:
    exec(compile(program,str(generated),"exec"),namespace)
except Exception:
    error=traceback.format_exc()
    if "report" in namespace:
        report=namespace["report"]
        try:
            if "base" in namespace:
                np=namespace["np"];jax=namespace["jax"]
                states=[("base",namespace["base"],namespace["p"],namespace.get("dc"))]
                for index,(_,plus,pp,minus,pm) in enumerate(namespace.get("pairs",[])):
                    states.extend(((f"plus-{index}",plus,pp,None),(f"minus-{index}",minus,pm,None)))
                for label,carry,parameters,derivative in states:
                    path=directory/f"exception-state-{namespace.get('step',0)}-{label}.npz"
                    arrays={name:np.asarray(value) for name,value in carry.variables.items()}
                    arrays.update(failure_code=np.asarray(carry.failure_code),failed_iteration=np.asarray(carry.failed_iteration))
                    arrays.update({"parameter_"+name:np.asarray(value) for name,value in parameters.items() if value is not None})
                    if derivative is not None:
                        arrays.update({"tangent_"+name:np.asarray(value) for name,value in derivative.variables.items() if value.dtype!=jax.dtypes.float0})
                    np.savez_compressed(path,**arrays)
                    report.setdefault("exception_snapshots",[]).append(dict(case=label,path=str(path),
                        actual_time_seconds=float(carry.variables.time),actual_iteration=int(carry.variables.itt),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        except Exception:
            report["exception_checkpoint_error"]=traceback.format_exc()
        report.update(status="error",error=error)
        namespace["save"]()
    raise
