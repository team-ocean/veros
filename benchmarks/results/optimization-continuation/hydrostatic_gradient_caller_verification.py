"""Verify the actual pressure-forcing caller before running any trajectory."""

from pathlib import Path
from copy import copy
import hashlib
import json
import os
import sys
import time

root = Path(__file__).resolve().parent
parent = root/"hydrostatic-gradient-stage-verification-gpu.json"
proof = json.loads(parent.read_text())
assert proof["status"] == "passed"
physics = root/"hydrostatic-gradient-stage/physics"
for name,digest in proof["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics/name).read_bytes()).hexdigest() == digest,name
directory = root/"hydrostatic-gradient-caller-verification"
assert not directory.exists()
directory.mkdir()
sys.path.insert(0,str(physics))
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from veros.core.external.solve_stream import prepare_forcing
from veros.routines import tracing_context

prior_path = root/"consistent-tke-pressure-fixed-long-gpu/result.json"
prior = json.loads(prior_path.read_text())
config = dict(prior["config"],steps=1,spinup_steps=0)
started = time.perf_counter()
output = directory/"result.json"
report = dict(status="running",config=config,
    producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config,source_directory=directory/"sources"), adopted=False,checks=[],ocean_steps=0,
    scope="Actual native prepare_forcing on saved global density and geometry with zeroed other momentum "
    "tendencies. Independent extended-precision column and curl reconstruction; caller JIT/JVP/VJP. "
    "This verifies wiring, offsets, signs and units without a full ocean step.")
write_result(output,report)
ocean = ResearchOcean(config,CASES["perturbation_trajectory"])
record = next(row for row in prior["prior_pass_snapshots"] if row["case"]=="base")
assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest()==record["sha256"]
report["snapshot"]=record
with np.load(record["path"]) as data:
    saved={name:data[name] for name in data.files if not name.startswith(("tangent_","parameter_"))}
values=copy(ocean.initial.variables)
with values.unlock():
    for name in values.fields(): setattr(values,name,jnp.asarray(saved[name]))
    values.tau,values.taum1,values.taup1=saved["taum1"],saved["taup1"],saved["tau"]
    for name in ("du","dv","du_mix","dv_mix"): setattr(values,name,jnp.zeros_like(getattr(values,name)))
old=int(saved["taum1"])
rho=saved["rho"][...,old]


def function(density):
    current=ocean.prepared._make_state(values)
    with current.variables.unlock(),tracing_context():
        current.variables.rho=current.variables.rho.at[...,old].set(density)
        result,aux=prepare_forcing(current)
        return jnp.concatenate((result.du[2:-2,2:-2,:,old].ravel(),result.dv[2:-2,2:-2,:,old].ravel(),aux[0].ravel()))


def reference(density):
    D=np.longdouble
    density=density.astype(D)
    dzw=saved["dzw"].astype(D)
    settings=prior["response_settings"]
    p=np.zeros_like(density)
    p[...,-1]=.5*density[...,-1]*D(settings["grav"])/D(settings["rho_0"])*dzw[-1]*saved["maskT"][...,-1]
    for k in range(density.shape[-1]-2,-1,-1):
        p[...,k]=saved["maskT"][...,k]*(p[...,k+1]+.5*dzw[k]*D(settings["grav"])/D(settings["rho_0"])*(density[...,k+1]+density[...,k]))
    du=np.zeros_like(p);dv=np.zeros_like(p)
    du[2:-2,2:-2]=-(p[3:-1,2:-2]-p[2:-2,2:-2])/(saved["cost"][None,2:-2,None].astype(D)*saved["dxu"][2:-2,None,None].astype(D))*saved["maskU"][2:-2,2:-2]
    dv[2:-2,2:-2]=-(p[2:-2,3:-1]-p[2:-2,2:-2])/saved["dyu"][None,2:-2,None].astype(D)*saved["maskV"][2:-2,2:-2]
    u=np.sum(du*saved["maskU"]*saved["dzt"].astype(D),axis=2)*saved["hur"].astype(D)
    v=np.sum(dv*saved["maskV"]*saved["dzt"].astype(D),axis=2)*saved["hvr"].astype(D)
    for item in (u,v): item[-2:]=item[2:4];item[:2]=item[-4:-2]
    forcing=np.zeros(saved["hur"].shape,dtype=D)
    forcing[2:-2,2:-2]=(v[3:-1,2:-2]-v[2:-2,2:-2])/(saved["cosu"][2:-2].astype(D)*saved["dxu"][2:-2,None].astype(D))-(saved["cost"][3:-1].astype(D)*u[2:-2,3:-1]-saved["cost"][2:-2].astype(D)*u[2:-2,2:-2])/(saved["cosu"][2:-2].astype(D)*saved["dyu"][2:-2].astype(D))
    return np.concatenate((du[2:-2,2:-2].ravel(),dv[2:-2,2:-2].ravel(),forcing.ravel()))


function=jax.jit(function)
actual=np.asarray(function(jnp.asarray(rho)))
expected=reference(rho)
split=np.prod(rho[2:-2,2:-2].shape)*2
np.testing.assert_allclose(actual[:split],expected[:split],rtol=1e-11,atol=1e-20)
np.testing.assert_allclose(actual[split:],expected[split:],rtol=1e-10,atol=1e-25)
report["checks"].append(dict(name="actual forcing caller and high-precision reference",passed=True,error_max=float(np.max(abs(actual-expected)))))
rng=np.random.default_rng(291)
direction=jnp.asarray(rng.normal(size=rho.shape))
product=jax.jvp(function,(jnp.asarray(rho),),(direction,))[1]
np.testing.assert_allclose(product,reference(np.asarray(direction)),rtol=1e-11,atol=1e-18)
seed=jnp.asarray(rng.normal(size=actual.shape))
transpose=jax.vjp(function,jnp.asarray(rho))[1](seed)[0]
np.testing.assert_allclose(jnp.vdot(seed,product),jnp.vdot(transpose,direction),rtol=1e-11,atol=1e-15)
report["checks"].append(dict(name="actual caller density JVP/VJP",passed=True))
report.update(status="passed",seconds=time.perf_counter()-started)
write_result(output,report)
print(json.dumps(dict(status=report["status"],checks=report["checks"],seconds=report["seconds"])))
