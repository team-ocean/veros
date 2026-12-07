"""Complete the annual diagnostic from its verified day-120 derivative prefix."""

from pathlib import Path
from copy import deepcopy
import hashlib
import json
import os
import sys
import time
import traceback

root=Path(__file__).resolve().parent
parent=root/"positive-tke-diffusion-annual-gpu/result.json"
annual=json.loads(parent.read_text())
assert annual["status"]=="stopped_derivative_gate" and annual["stop_day"]==120
finer_path=root/"positive-tke-diffusion-annual-finer/result.json"
finer=json.loads(finer_path.read_text())
assert finer["status"]=="measured" and len(finer["measurements"])==1
assert all(finer["measurements"][0][name+"_passed"] for name in ("heat","amoc"))
assert finer["parent"]==dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
assert finer["provenance"]["source_sha256"]==annual["provenance"]["source_sha256"]
physics=Path(annual["physics_parent"]["path"]).parent/"physics"
for name,digest in annual["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics/name).read_bytes()).hexdigest()==digest,name
directory=root/"positive-tke-diffusion-annual-resume"
assert not directory.exists()
directory.mkdir()
output=directory/"result.json"
sys.path.insert(0,str(physics))
os.environ.update(JAX_PLATFORMS="cuda,cpu",XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started=time.perf_counter()
config=dict(annual["config"])
report=dict(status="running",config=config,
    producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    finer_parent=dict(path=str(finer_path),sha256=hashlib.sha256(finer_path.read_bytes()).hexdigest()),
    physics_parent=annual["physics_parent"],native_prepared_initial_snapshot=annual["native_prepared_initial_snapshot"],
    preparation="Reuse the exact new-model native preparation and complete day-120 states; no preparation or AD prefix repeat.",
    retained_prefix_measurements=deepcopy(annual["measurements"]),measurements=[],state_snapshots=[],restart_snapshots=[],
    provenance=collect(config,source_directory=directory/"sources"),adopted=False,completed_case=False,
    scope="Source-bound staged completion of the new-model annual derivative diagnostic. Retain the stopped "
    "three-scale prefix; independently recheck the fourth forward pair and original two-match gate at day 120. "
    "Continue all four pairs and the saved tangent to day 360. Original tolerances and coarse failures remain.")


def save():
    report["seconds"]=time.perf_counter()-started
    write_result(output,report)


def states():
    return [("base",base,parameters,tangent)]+[(f"{label}-{index}",carry,params,None)
        for index,(_,plus,pp,minus,pm) in enumerate(pairs) for label,carry,params in (("plus",plus,pp),("minus",minus,pm))]


def checkpoint(step,prefix="state"):
    for label,carry,params,derivative in states():
        path=directory/f"{prefix}-{step}-{label}.npz"
        arrays={name:np.asarray(value) for name,value in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code),failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update({"parameter_"+name:np.asarray(value) for name,value in params.items() if value is not None})
        if derivative is not None:
            arrays.update({"tangent_"+name:np.asarray(value) for name,value in derivative.variables.items() if value.dtype!=jax.dtypes.float0})
        np.savez_compressed(path,**arrays)
        report["state_snapshots"].append(dict(step=step,case=label,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            actual_time_seconds=float(carry.variables.time),actual_iteration=int(carry.variables.itt)))


save()
try:
    ocean=ResearchOcean(dict(config,spinup_steps=0),CASES["perturbation_trajectory"])
    initial=Path(annual["native_prepared_initial_snapshot"]["path"])
    assert hashlib.sha256(initial.read_bytes()).hexdigest()==annual["native_prepared_initial_snapshot"]["sha256"]
    with np.load(initial) as archive:
        ocean.initial=ocean.prepared.replace_variables(ocean.initial,**{name:jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()})
    provider=Response(ocean,(2,3,6,7),dict(config,spinup_steps=0)).finite_provider()
    provider.activate("tangent")
    point=jnp.zeros(4);direction=jnp.arange(1,5,dtype=jnp.float64);direction/=jnp.linalg.norm(direction)
    (template,parameter_template),(tangent_template,dp)=jax.jvp(lambda z:provider.controls(z,0,0),(point,),(direction,))
    report["response_settings"]=dict(ocean.sim.state.settings.items())
    assert report["response_settings"]==annual["response_settings"]

    def load(record,label):
        path=Path(record["path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record["sha256"]
        report["restart_snapshots"].append(dict(restart_label=label,**record))
        with np.load(path) as archive:
            carry=ocean.prepared.replace_variables(template,**{name:jnp.asarray(archive[name]) for name in template.variables.fields()})
            params={name:jnp.asarray(archive["parameter_"+name]) if value is not None else None for name,value in parameter_template.items()}
            derivative=(ocean.prepared.replace_variables(tangent_template,**{name:jnp.asarray(archive["tangent_"+name])
                for name,value in tangent_template.variables.items() if value.dtype!=jax.dtypes.float0}) if label=="base" else None)
        ocean.prepared.check_status(carry)
        return carry,params,derivative

    def original(label):
        return next(row for row in annual["state_snapshots"] if row["step"]==120 and row["case"]==label)

    base,parameters,tangent=load(original("base"),"base")
    pairs=[]
    for index,sample in enumerate(annual["measurements"][-1]["finite_differences"]):
        plus,pp,_=load(original(f"plus-{index}"),f"plus-{index}")
        minus,pm,_=load(original(f"minus-{index}"),f"minus-{index}")
        pairs.append((sample["epsilon"],plus,pp,minus,pm))
    epsilon=finer["measurements"][0]["epsilon"]
    plus,pp,_=load(next(row for row in finer["snapshots"] if row["case"]=="plus"),"plus-3")
    minus,pm,_=load(next(row for row in finer["snapshots"] if row["case"]=="minus"),"minus-3")
    pairs.append((epsilon,plus,pp,minus,pm))

    def measure(step):
        value,product=jax.jvp(ocean.observe,(base,),(tangent,))
        row=dict(step=step,finite_differences=[])
        for name,index in (("heat",ocean.heat_index),("amoc",ocean.amoc_index)):
            row[name+"_value"]=float(value[index]);row[name+"_jvp"]=float(product[index])
        for epsilon,plus,pp,minus,pm in pairs:
            fd=np.asarray((ocean.observe(plus)-ocean.observe(minus))/(2*epsilon))
            sample=dict(epsilon=epsilon,fields={})
            for name,index in (("heat",ocean.heat_index),("amoc",ocean.amoc_index)):
                sample[name]=float(fd[index]);sample[name+"_passed"]=bool(np.isclose(fd[index],product[index],rtol=2e-3,atol=1e-8))
            for name,mask in (("temp","maskT"),("salt","maskT"),("tke","maskW"),("eke","maskW")):
                wet=np.asarray(getattr(base.variables,mask)[2:-2,2:-2])>0
                ad=np.asarray(getattr(tangent.variables,name)[2:-2,2:-2,:,base.variables.tau])
                secant=np.asarray((getattr(plus.variables,name)[2:-2,2:-2,:,plus.variables.tau]-getattr(minus.variables,name)[2:-2,2:-2,:,minus.variables.tau])/(2*epsilon))
                sample["fields"][name]=dict(tangent_norm=float(np.linalg.norm(ad[wet])),secant_norm=float(np.linalg.norm(secant[wet])),
                    relative_error=float(np.linalg.norm((secant-ad)[wet])/max(np.linalg.norm(ad[wet]),1e-30)))
            row["finite_differences"].append(sample)
        row["matches"]={name:sum(sample[name+"_passed"] for sample in row["finite_differences"]) for name in ("heat","amoc")}
        return row

    prefix=measure(120)
    for name in ("heat","amoc"):
        for suffix in ("_value","_jvp"):
            np.testing.assert_allclose(prefix[name+suffix],annual["measurements"][-1][name+suffix],rtol=1e-13,atol=1e-13)
        np.testing.assert_allclose(prefix["finite_differences"][-1][name],finer["measurements"][0][name],rtol=1e-10,atol=1e-8)
    assert min(prefix["matches"].values())>=2
    report.update(prefix_gate_rechecked=True,prefix_original_matches=annual["matching_finite_differences"])
    report["measurements"].append(prefix);save()
    for step in range(121,361):
        _,tangent=provider.tangent_step(base,parameters,tangent,dp)
        base,_=ocean.prepared.step(base,parameters=parameters)
        updated=[]
        for epsilon,plus,pp,minus,pm in pairs:
            plus,_=ocean.prepared.step(plus,parameters=pp);minus,_=ocean.prepared.step(minus,parameters=pm)
            updated.append((epsilon,plus,pp,minus,pm))
        pairs=updated
        codes=np.asarray(jnp.stack([carry.failure_code for _,carry,_,_ in states()]))
        if np.any(codes):
            report.update(native_failure_step=step,native_failure_codes=codes.tolist());checkpoint(step);save()
            ocean.prepared.check_status(states()[int(np.flatnonzero(codes)[0])][1])
        if step%120:continue
        row=measure(step);report["measurements"].append(row);checkpoint(step);save()
        print(json.dumps(dict(step=step,matches=row["matches"])),flush=True)
        if min(row["matches"].values())<2:
            report.update(status="stopped_derivative_gate",stop_day=step);break
    else:
        rows=report["measurements"]
        ad=float(np.mean([row["heat_jvp"] for row in rows]))
        report["mean_heat_products"]=dict(jvp=ad,finite_differences=[])
        for index,(epsilon,*_) in enumerate(pairs):
            fd=float(np.mean([row["finite_differences"][index]["heat"] for row in rows]))
            report["mean_heat_products"]["finite_differences"].append(dict(epsilon=epsilon,value=fd,passed=bool(np.isclose(fd,ad,rtol=2e-3,atol=1e-8))))
        report["terminal_products"]={name:dict(jvp=rows[-1][name+"_jvp"],finite_differences=[
            dict(epsilon=sample["epsilon"],value=sample[name],passed=sample[name+"_passed"]) for sample in rows[-1]["finite_differences"]]) for name in ("heat","amoc")}
        report["status"]="completed"
    save()
except Exception:
    error=traceback.format_exc()
    try:
        if "pairs" in locals() and "tangent" in locals():checkpoint(locals().get("step",120),prefix="exception")
    except Exception:report["checkpoint_error"]=traceback.format_exc()
    report.update(status="error",error=error);save();raise
