"""Finish the staged physical audit from retained inputs and accepted moments."""
from pathlib import Path
import hashlib
import json
import sys
import time as clock
import traceback
import types

import numpy as np

B = Path(__file__).resolve().parent
SP = B / "eos5-staged-funded-mixing-audit-v2-specification.json"
SPEC = json.loads(SP.read_text())
sys.path.insert(0,SPEC["mpmath_path"])
import mpmath as mp
from eos5_staged_column_audit_v2 import audit_column
from eos5_preceding_shear_reference_v2 import reference_mapping
from eos5_column_reference_v2 import functions

mp.mp.dps = 80
OUT = B / "eos5-staged-funded-mixing-audit-v2-cpu"
OUT.mkdir(exist_ok=False)
START = clock.perf_counter()
L = np.longdouble
report = dict(status="running",stage="admission",checks=[],MP_event_references=0,MP_event_exponentials=0,
              MP_CN_solves=0,pressure_integrals=0,MP_work_density_evaluations=0,
              new_physical_roots=0,new_native_momentum=0,new_AD=0)
def ref(p):
    p = Path(p)
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(v):
    assert ref(v["path"]) == v
    return Path(v["path"])


def load(v):
    return json.loads(checked(v).read_text())


def arrays(v):
    with np.load(checked(v), allow_pickle=False) as z:
        return {n: z[n] for n in z.files}


def save():
    report["seconds"] = clock.perf_counter() - START
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(v, name):
    report["checks"].append(dict(name=name, passed=bool(v)))
    save()
    assert bool(v), name


label = "common"


def snapshot(name, values):
    p = OUT / (label + "-" + name + ".npz")
    np.savez_compressed(p, **values)
    return ref(p)



try:
    checked(SPEC["producer"])
    for dep in SPEC["sources"]:
        checked(dep)
    saved = load(SPEC["saved_solve"])
    check(saved["status"]=="failed" and saved["stage"]=="independent-physical-audit"
          and saved["physical_roots"]==1 and saved["root_iterates"]<=16
          and all(x["passed"] for x in saved["checks"]),"retained solve and localized audit failure")
    check(len(saved["independent_ODEs"])==2 and all(
        item["passed"] for ode in saved["independent_ODEs"] for item in ode["comparisons"]),
        "independently verified constitutive-law trajectories")
    for ode in saved["independent_ODEs"]:
        checked(ode["fields"])
    first = load(SPEC["first_step"])
    host = arrays(saved["inputs"])
    out, trace = arrays(saved["accepted"]), arrays(saved["accepted_event"])
    before = dict(arrays(first["initial"]),high=host["high"],low=host["low"])
    check(np.array_equal(before["energy"],host["energy"]) and host["high"].shape[0]==2,
          "retained two tracer fields and original turbulent energy")
    selection = load(SPEC["selection"])
    profile = arrays(selection["selected"]["profiles"])
    historical = load(SPEC["historical_parent"])
    settings = dict(historical["response_settings"],dt_mom=900.,dt_tracer=43200.)
    text = checked(SPEC["EOS_source"]).read_text()
    G = functions(text,types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max))
    F = functions(text,np)
    for key in list(F):
        if key=="rho0" or (key.startswith("v") and key[1:].isdigit()):
            F[key]=L(F[key])
    label = "staged-funded"
    check(int(trace["status"])==0 and bool(trace["continuous_branch_certified"]),
          "saved accepted event trace")
    entry = dict(accepted=saved["accepted"],accepted_event=saved["accepted_event"])
    report.update(physical=entry,saved_solve=SPEC["saved_solve"],stage="independent-physical-audit")
    audit = types.FunctionType(audit_column.__code__,dict(audit_column.__globals__,
                                                          reference_mapping=reference_mapping))
    carry = audit(entry,out,trace,host,before,settings,profile,G,F,report,check,save,snapshot,arrays,
                  SPEC["PE_recovery_bound_J"],label)
    check(np.array_equal(carry["previous_source"],host["friction_rate"])
          and np.array_equal(carry["preceding_shear"],host["outgoing_shear"]),
          "carry measured work once and newly generated separate shear")
    check(report["MP_event_references"]==1 and report["MP_CN_solves"]==2
          and report["pressure_integrals"]==8 and report["MP_work_density_evaluations"]==12
          and report["new_physical_roots"]==0 and report["new_native_momentum"]==0
          and report["new_AD"]==0,"bounded audit of retained solve")
    report.update(status="verified",stage="complete",staged_funded_mixing_verified=True,
                  scope="Native momentum stage followed by independent vertical tracer and turbulent-energy solve. Fixed measured work, finite eddy donor, and carried preceding shear enter separately.")
except Exception:
    report.update(status="failed",error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__),specification=ref(SP))
    save()
print(json.dumps({k:report.get(k) for k in ("status","stage","staged_funded_mixing_verified","physical","error")}))
if report["status"]!="verified":
    raise SystemExit(1)
