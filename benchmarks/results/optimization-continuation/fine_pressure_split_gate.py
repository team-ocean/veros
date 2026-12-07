"""Inspect a saved refined eigenmode without rebuilding training trajectories."""

from pathlib import Path
import hashlib
import json
import sys
import time

root = Path(__file__).parent
directory = root / "fine-pressure-split-gate"
assert not (directory / "products.json").exists()
directory.mkdir(exist_ok=True)
frozen = root / "statistics-perturbation-resume"
manifest = json.loads((frozen / "physics-manifest.json").read_text())
physics = (frozen / "physics").resolve()
for name, digest in {**manifest["physics_source_sha256"], **manifest["native_extensions"]}.items():
    assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest
sys.path.insert(0, str(physics))
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from veros.ocean_response import OceanMap


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


parent = root / "fine-projected-correction/products.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "measured"
assert {name: digest for name, digest in prior["provenance"]["source_sha256"].items()
        if name.startswith("veros/")} == manifest["physics_source_sha256"]
snapshot = Path(prior["iterations"][0]["snapshot"]["path"])
assert reference(snapshot)["sha256"] == prior["iterations"][0]["snapshot"]["sha256"]
with np.load(snapshot) as data:
    state, inputs = data["state"], data["inputs"]
    vector, old_image = data["vector"], data["mapped_vector"]
started = time.perf_counter()
report = dict(
    status="running", producer=reference(Path(__file__)), parent=reference(parent), snapshot=reference(snapshot),
    frozen_manifest=reference(frozen / "physics-manifest.json"),
    current_model_sources=[reference(Path(name)) for name in (
        "benchmarks/ad_demos/research_ocean.py", "benchmarks/ad_demos/adjusted_basin.py")],
    new_reference_training_steps=0, new_inverse_solves=0, new_ocean_operator_calls=0,
)
output = directory / "products.json"


def save():
    report["seconds"] = time.perf_counter() - started
    output.write_text(json.dumps(report, indent=2) + "\n")


save()
# The Cartesian basin has uniform aligned cells. Saved dynamic inputs restore
# every floating field; this setup supplies only matching shapes and discrete masks.
ocean = ResearchOcean(prior["config"], CASES["closure_equilibrium"])
settings = dict(ocean.sim.state.settings.items())
settings.update(nx=16, ny=20, nz=8, dt_tracer=10800.0, dt_mom=150.0)
fine = type(ocean.sim)(override=settings)
fine.setup()
prepared = fine.prepare_integrator(record_diagnostics=(), checkpoint=True)
adapter = OceanMap(prepared, {}, lambda c: jnp.zeros(1))
assert state.size == adapter.state.size == 76032
carry, parameters = adapter.inputs.unpack(inputs)
np.testing.assert_array_equal(adapter.inputs.pack((carry, parameters)), inputs)
mapped = np.asarray(adapter.mapping(state, inputs))
report["new_ocean_operator_calls"] += 1
report["root_residual"] = float(np.max(abs(state - mapped)))
assert report["root_residual"] < 1e-11
save()
zero = jnp.zeros_like(inputs)
image = (np.asarray(adapter.product(state, inputs, vector.real, zero))
         + 1j * np.asarray(adapter.product(state, inputs, vector.imag, zero)))
report["new_ocean_operator_calls"] += 2
report["saved_image_relative_difference"] = float(np.linalg.norm(image - old_image) / np.linalg.norm(old_image))
np.testing.assert_allclose(image, old_image, rtol=1e-9, atol=1e-11)
value = np.vdot(vector, image) / np.vdot(vector, vector)
residual = image - value * vector
report["candidate"] = dict(real=float(value.real), imag=float(value.imag), modulus=float(abs(value)),
                           original_residual=float(np.linalg.norm(residual) / np.linalg.norm(vector)))

from fine_sparse_coordinates import build,pressure_embedding
layout_parent=root/"fine-mode-layout/products.json"
layout=json.loads(layout_parent.read_text())
layout_path=Path(layout["layout_snapshot"]["path"])
assert reference(layout_path)["sha256"]==layout["layout_snapshot"]["sha256"]
with np.load(layout_path) as data:
    arrays={name:data[name] for name in data.files}
core,embed,lift,kinematic_error,embedding=build(layout,arrays)
pressure_map=pressure_embedding(layout,arrays,core)
field_layout={row["name"]:row for row in layout["fields"]}
psi=field_layout["psi"]
p_full=psi["offset"]+np.arange(psi["size"]//3)*3
reverse=np.full(state.size,-1,dtype=int); reverse[core]=np.arange(core.size)
p_reduced=reverse[p_full]
assert np.all(p_reduced>=0)
local_prepared=fine.prepare_integrator(record_diagnostics=(),checkpoint=True)
solver=local_prepared._template._linear_solver
original=solver._linear_solve
@jax.jit
def fixed_pressure(rhs,boundary,coefficients):
    solution,converged=original(rhs,boundary,coefficients)
    return jax.lax.stop_gradient(solution),converged
solver._linear_solve=fixed_pressure
local_prepared._compiled_step=jax.jit(jax.checkpoint(local_prepared._step))
local_adapter=OceanMap(local_prepared,{},lambda c:jnp.zeros(1))
local_primal=np.asarray(local_adapter.mapping(state,inputs))
report["new_ocean_operator_calls"]+=1
report["primal_max_difference"]=float(np.max(abs(local_primal-mapped)))
np.testing.assert_allclose(local_primal,mapped,rtol=1e-12,atol=1e-12)
report.update(layout_parent=reference(layout_parent),coordinate_source=reference(root/"fine_sparse_coordinates.py"),
              reduced_dimension=core.size,pressure_columns=pressure_map.shape[1],split_checks=[],support_checks=[])
save()
def apply(which,v):
    result=np.asarray(which.product(state,inputs,embed(v),zero))[core]
    report["new_ocean_operator_calls"]+=1
    return result
rng=np.random.default_rng(1015)
for trial in range(2):
    tangent=rng.normal(size=core.size)
    np.testing.assert_allclose(embedding@tangent,embed(tangent),rtol=1e-14,atol=1e-14)
    full=apply(adapter,tangent)
    local=apply(local_adapter,tangent)
    projected=pressure_map@(psi["scale"]*full[p_reduced])
    error=float(np.linalg.norm(full-local-projected)/np.linalg.norm(full-local))
    report["split_checks"].append(dict(trial=trial,relative_split_residual=error,
                                      local_pressure_output_maximum=float(np.max(abs(local[p_reduced])))))
    save()
    assert error<1e-9,error
    assert np.max(abs(local[p_reduced]))<1e-13
# Record each retained coordinate's native horizontal location.
locations=np.empty((state.size,2),dtype=int)
for row in layout["fields"]:
    ijk=np.unravel_index(arrays["indices_"+row["name"]],row["shape"])
    locations[row["offset"]:row["offset"]+row["size"]]=np.column_stack(ijk[:2])
local_locations=locations[core]
for name,slot in (("temp",0),("salt",0),("u",0),("v",0),("du",1),("dv",1),("dtemp",1),("dsalt",1),("psi",0)):
    row=field_layout[name]
    candidates=np.flatnonzero((core>=row["offset"])&(core<row["offset"]+row["size"]))
    for target_i,target_j in ((10,12),(2,2)):
        distance=np.sum(abs(local_locations[candidates]-np.array([target_i,target_j])),axis=1)
        column=candidates[np.argmin(distance)]
        tangent=np.zeros(core.size); tangent[column]=1
        image=apply(local_adapter,tangent)
        active=abs(image)>64*np.finfo(float).eps*max(float(np.max(abs(image))),1e-30)
        radius=int(np.max(abs(local_locations[active]-local_locations[column]),initial=0))
        report["support_checks"].append(dict(name=name,slot=slot,column=int(column),location=local_locations[column].tolist(),radius=radius,
                                            max_value=float(np.max(abs(image))),nonzero_rows=int(np.sum(active))))
        save()
        assert radius<=(2 if name in ("temp","salt","u","v") else 0),(name,radius)
        if name=="psi": assert np.max(abs(image))<1e-13
report.update(status="passed",scope="Native derivative decomposition on the fixed refined basin. The primal pressure solve is unchanged; only its derivative is suppressed for the local component. The full reduced Jacobian must equal this component plus the analytic pressure insertion times the original pressure-output derivative. Two random split checks and center/edge impulse support checks precede any sparse assembly. This is not an eigenpair or branch-stability result.")
target=directory/"operators.npz"
np.savez_compressed(target,core=core,p_reduced=p_reduced,locations=local_locations,state=state,inputs=inputs,
                    embedding_data=embedding.data,embedding_indices=embedding.indices,embedding_indptr=embedding.indptr,
                    pressure_data=pressure_map.data,pressure_indices=pressure_map.indices,pressure_indptr=pressure_map.indptr)
report["snapshot"]=reference(target)
save()
print(json.dumps(dict(seconds=report["seconds"],dimension=core.size,split=report["split_checks"],supports=report["support_checks"])))
