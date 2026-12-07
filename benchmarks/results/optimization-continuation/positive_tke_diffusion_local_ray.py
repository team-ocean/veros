"""Test a saved finite-response tangent ray before another full trajectory."""

from pathlib import Path
import hashlib
import json
import os
import sys
import time
import traceback

root=Path(__file__).resolve().parent
parent=root/"positive-tke-diffusion-full-step-gpu/result.json"
proof=json.loads(parent.read_text())
assert proof["status"]=="passed"
physics=root/"positive-tke-diffusion-stage/physics"
for name,digest in proof["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics/name).read_bytes()).hexdigest()==digest,name
prior_path=root/"consistent-tke-pressure-fixed-long-gpu/result.json"
prior=json.loads(prior_path.read_text())
directory=root/"positive-tke-diffusion-local-ray"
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
config=dict(prior["config"],steps=960,spinup_steps=0)
report=dict(status="running",config=config,
    producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    prior=dict(path=str(prior_path),sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest()),
    provenance=collect(config,source_directory=directory/"sources"), adopted=False,completed_case=False,
    measurements=[],snapshots=[],
    scope="Positive-TKE-diffusion 120-day continuation from the exact old day-840 base and tangent. "
    "Perturb the complete floating-point carry and parameters affinely along that tangent at "
    "1e-7, 1e-8 and 1e-9. These are local restart-state rays, not complete forcing trajectories; "
    "they remove nonlinear and roundoff differences accumulated before day 840. The incoming base and tangent belong to the old model; this is a hybrid local diagnostic, not a new-model prepared trajectory.")


def save():
    report["seconds"]=time.perf_counter()-started
    write_result(output,report)


save()
try:
    ocean=ResearchOcean(config,CASES["perturbation_trajectory"])
    provider=Response(ocean,(2,3,6,7),config).finite_provider()
    provider.activate("tangent")
    point=jnp.zeros(4)
    direction=jnp.arange(1,5,dtype=jnp.float64)
    direction/=jnp.linalg.norm(direction)
    (template,parameters_template),(tangent_template,dp)=jax.jvp(lambda z:provider.controls(z,0,0),(point,),(direction,))
    record=next(row for row in prior["prior_pass_snapshots"] if row["case"]=="base")
    assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest()==record["sha256"]
    report["restart"]=record
    with np.load(record["path"]) as data:
        base=ocean.prepared.replace_variables(template,**{name:jnp.asarray(data[name]) for name in template.variables.fields()})
        tangent=ocean.prepared.replace_variables(tangent_template,**{name:jnp.asarray(data["tangent_"+name]) for name,value in tangent_template.variables.items() if value.dtype!=jax.dtypes.float0})
        parameters={name:jnp.asarray(data["parameter_"+name]) if value is not None else None for name,value in parameters_template.items()}
    assert dict(ocean.sim.state.settings.items())==prior["response_settings"]

    def ray(epsilon):
        carry=ocean.prepared.replace_variables(base,**{name:value+epsilon*getattr(tangent.variables,name)
            for name,value in base.variables.items() if jnp.issubdtype(value.dtype,jnp.inexact)})
        params={name:value+epsilon*dp[name] if value is not None else None for name,value in parameters.items()}
        return carry,params

    pairs=[]
    for epsilon in (1e-7,1e-8,1e-9):
        plus,pp=ray(epsilon);minus,pm=ray(-epsilon)
        pairs.append((epsilon,plus,pp,minus,pm))
    for step in range(841,961):
        _,tangent=provider.tangent_step(base,parameters,tangent,dp)
        base,_=ocean.prepared.step(base,parameters=parameters)
        updated=[]
        for epsilon,plus,pp,minus,pm in pairs:
            plus,_=ocean.prepared.step(plus,parameters=pp)
            minus,_=ocean.prepared.step(minus,parameters=pm)
            updated.append((epsilon,plus,pp,minus,pm))
        pairs=updated
        carries=[base]+[carry for _,plus,_,minus,_ in pairs for carry in (plus,minus)]
        codes=np.asarray(jnp.stack([carry.failure_code for carry in carries]))
        if np.any(codes):
            report.update(native_failure_step=step,native_failure_codes=codes.tolist())
            save()
            ocean.prepared.check_status(carries[int(np.flatnonzero(codes)[0])])
    value,product=jax.jvp(ocean.observe,(base,),(tangent,))
    report["base_products"]={name:dict(value=float(value[index]),jvp=float(product[index]),
        original_value=prior["measurements"][-1][name+"_value"],original_jvp=prior["measurements"][-1][name+"_jvp"])
        for name,index in (("heat",ocean.heat_index),("amoc",ocean.amoc_index))}
    for epsilon,plus,pp,minus,pm in pairs:
        fd=np.asarray((ocean.observe(plus)-ocean.observe(minus))/(2*epsilon))
        row=dict(epsilon=epsilon,fields={})
        for name,index in (("heat",ocean.heat_index),("amoc",ocean.amoc_index)):
            row[name]=float(fd[index]);row[name+"_passed"]=bool(np.isclose(fd[index],product[index],rtol=2e-3,atol=1e-8))
        for name,mask in (("temp","maskT"),("salt","maskT"),("tke","maskW"),("eke","maskW")):
            wet=np.asarray(getattr(base.variables,mask)[2:-2,2:-2])>0
            ad=np.asarray(getattr(tangent.variables,name)[2:-2,2:-2,:,base.variables.tau])
            secant=np.asarray((getattr(plus.variables,name)[2:-2,2:-2,:,plus.variables.tau]-getattr(minus.variables,name)[2:-2,2:-2,:,minus.variables.tau])/(2*epsilon))
            row["fields"][name]=dict(tangent_norm=float(np.linalg.norm(ad[wet])),secant_norm=float(np.linalg.norm(secant[wet])),relative_error=float(np.linalg.norm((secant-ad)[wet])/max(np.linalg.norm(ad[wet]),1e-30)))
        report["measurements"].append(row)
    states=[("base",base,parameters,tangent)]+[(f"{sign}-{epsilon}",carry,params,None)
        for epsilon,plus,pp,minus,pm in pairs for sign,carry,params in (("plus",plus,pp),("minus",minus,pm))]
    for label,carry,params,derivative in states:
        path=directory/(label+".npz")
        arrays={name:np.asarray(value) for name,value in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code),failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update({"parameter_"+name:np.asarray(value) for name,value in params.items() if value is not None})
        if derivative is not None:arrays.update({"tangent_"+name:np.asarray(value) for name,value in derivative.variables.items() if value.dtype!=jax.dtypes.float0})
        np.savez_compressed(path,**arrays)
        report["snapshots"].append(dict(case=label,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    report["matches"]={name:sum(row[name+"_passed"] for row in report["measurements"]) for name in ("heat","amoc")}
    report["status"]="measured"
    save()
    print(json.dumps(dict(status=report["status"],products=report["base_products"],measurements=report["measurements"],matches=report["matches"],seconds=report["seconds"])))
except Exception:
    report.update(status="error",error=traceback.format_exc());save();raise
