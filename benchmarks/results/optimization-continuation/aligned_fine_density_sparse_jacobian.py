"""Assemble the corrected-domain near-root Jacobian before exact state correction."""

from pathlib import Path
import hashlib
import json
import sys
import time

root = Path(__file__).parent
directory = root / "aligned-fine-density-sparse-jacobian"
assert not (directory / "products.json").exists()
directory.mkdir(exist_ok=True)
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


parent = root / "aligned-fine-equilibrium-density-root.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "measured" and prior["root_converged"] and prior["residual"] < 1e-12
snapshot = Path(prior["state_snapshot"]["path"])
assert reference(snapshot)["sha256"] == prior["state_snapshot"]["sha256"]
with np.load(snapshot) as data:
    state, inputs = data["state"], data["inputs"]
native_parent = root / "fine-sparse-current-verification/products.json"
native = json.loads(native_parent.read_text())
vector_path = Path(native["snapshot"]["path"])
assert reference(vector_path)["sha256"] == native["snapshot"]["sha256"]
with np.load(vector_path) as data:
    vector = data["full_vectors"][1]
assert np.linalg.norm(vector.imag) > 0
started = time.perf_counter()
report = dict(
    status="running", producer=reference(Path(__file__)), parent=reference(parent), snapshot=reference(snapshot),
    saved_mode_parent=reference(native_parent),
    current_model_sources=[reference(Path(name)) for name in (
        "benchmarks/ad_demos/research_ocean.py", "benchmarks/ad_demos/adjusted_basin.py")],
    new_reference_training_steps=0, new_inverse_solves=0, new_ocean_operator_calls=0,
)
from benchmarks.ad_demos.provenance import collect
report["provenance"] = collect(prior["config"], source_directory=directory / "sources")
report["root_gate_passed"] = True
output = directory / "products.json"


def save():
    report["seconds"] = time.perf_counter() - started
    output.write_text(json.dumps(report, indent=2) + "\n")


save()
# The Cartesian basin has uniform aligned cells. Saved dynamic inputs restore
# every floating field; this setup supplies only matching shapes and discrete masks.
ocean = ResearchOcean(prior["config"], CASES["closure_equilibrium"])
settings = dict(ocean.sim.state.settings.items())
from benchmarks.ad_demos.grid_reference import refined_horizontal_origins
settings.update(nx=16, ny=20, nz=8, dt_tracer=10800.0, dt_mom=150.0,
                **refined_horizontal_origins(ocean.initial.variables, ocean.sim.state.settings, 2))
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
assert report["root_residual"] < 1e-12
save()
zero = jnp.zeros_like(inputs)
image = (np.asarray(adapter.product(state, inputs, vector.real, zero))
         + 1j * np.asarray(adapter.product(state, inputs, vector.imag, zero)))
report["new_ocean_operator_calls"] += 2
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

from scipy import sparse
from veros.integration import IntegrationState
preflight=root/"fine-pressure-split-verification.json"
preflight_data=json.loads(preflight.read_text())
assert preflight_data["status"]=="passed"
report.update(preflight=reference(preflight),phase="local_assembly",color_calls=0,native_vjp_calls=0)
locations=np.empty((state.size,2),dtype=int)
metadata={}
for row in layout["fields"]:
    ijk=np.unravel_index(arrays["indices_"+row["name"]],row["shape"])
    locations[row["offset"]:row["offset"]+row["size"]]=np.column_stack(ijk[:2])
    selection=np.flatnonzero((core>=row["offset"])&(core<row["offset"]+row["size"]))
    if selection.size:
        native_indices=arrays["indices_"+row["name"]][core[selection]-row["offset"]]
        coords=np.column_stack(np.unravel_index(native_indices,row["shape"]))
        metadata[row["name"]]=(selection,coords)
local_locations=locations[core]
triplets=[[],[],[]]
local_pressure_roundoff=0.
unassigned_roundoff=0.
for name in ("temp","salt","u","v","du","dv","dtemp","dsalt"):
    selection,coordinates=metadata[name]
    radius=2 if name in ("temp","salt","u","v") else 0
    modulus=2*radius+1
    lookup=np.full((20,24,8),-1,dtype=int)
    lookup[coordinates[:,0],coordinates[:,1],coordinates[:,2]]=selection
    for level in range(8):
        for ci in range(modulus):
            for cj in range(modulus):
                columns=selection[(coordinates[:,2]==level)&(coordinates[:,0]%modulus==ci)&(coordinates[:,1]%modulus==cj)]
                if not columns.size: continue
                tangent=np.zeros(core.size); tangent[columns]=1
                values=apply(local_adapter,tangent)
                local_pressure_roundoff=max(local_pressure_roundoff,float(np.max(abs(values[p_reduced]))))
                assert np.max(abs(values[p_reduced]))<1e-12
                values[p_reduced]=0
                ii=local_locations[:,0]+((ci-local_locations[:,0]+radius)%modulus-radius)
                jj=local_locations[:,1]+((cj-local_locations[:,1]+radius)%modulus-radius)
                in_bounds=(ii>=0)&(ii<20)&(jj>=0)&(jj<24)
                decoded=np.full(core.size,-1,dtype=int)
                decoded[in_bounds]=lookup[ii[in_bounds],jj[in_bounds],level]
                missing=(decoded<0)
                unassigned_roundoff=max(unassigned_roundoff,float(np.max(abs(values[missing]),initial=0)))
                assert np.max(abs(values[missing]),initial=0)<1e-11,(name,level,ci,cj)
                used=(decoded>=0)&(values!=0)
                triplets[0].append(np.flatnonzero(used).astype(np.int32))
                triplets[1].append(decoded[used].astype(np.int32))
                triplets[2].append(values[used])
                report["color_calls"]+=1
                if report["color_calls"]%32==0: save()
rows,cols,data=(np.concatenate(part) for part in triplets)
local_matrix=sparse.coo_matrix((data,(rows,cols)),shape=(core.size,core.size)).tocsc()
local_matrix.sum_duplicates()
local_path=directory/"local.npz"
sparse.save_npz(local_path,local_matrix)
report.update(local_matrix=reference(local_path),local_nonzeros=local_matrix.nnz,
              local_pressure_roundoff=local_pressure_roundoff,unassigned_roundoff=unassigned_roundoff,local_holdouts=[])
save()
for trial in range(3):
    tangent=rng.normal(size=core.size)
    measured=apply(local_adapter,tangent)
    expected=local_matrix@tangent
    error=float(np.linalg.norm(expected-measured)/np.linalg.norm(measured))
    report["local_holdouts"].append(dict(trial=trial,relative_error=error))
    save()
    assert error<1e-10,error
report["phase"]="pressure_rows"
save()
dev_state,dev_inputs=jnp.asarray(state),jnp.asarray(inputs)
@jax.jit
def state_transpose(x,u,seed):
    result,code,iteration=adapter.equilibrium_transpose(x,u,seed)
    return result[0],code,iteration

def pressure_transpose(seed):
    dx,code,iteration=state_transpose(dev_state,dev_inputs,jnp.asarray(seed))
    prepared.check_status(IntegrationState(None,{},code,iteration))
    report["new_ocean_operator_calls"]+=1
    report["native_vjp_calls"]+=1
    return np.asarray(embedding.T@np.asarray(dx))

check_vector=rng.normal(size=core.size)
weights=rng.normal(size=p_reduced.size)
full_action=apply(adapter,check_vector)
seed=np.zeros(state.size); seed[p_full]=psi["scale"]*weights
transpose=pressure_transpose(seed)
lhs=weights@(psi["scale"]*full_action[p_reduced])
rhs=transpose@check_vector
report["pressure_transpose_dot_relative_error"]=float(abs(lhs-rhs)/max(abs(lhs),abs(rhs),1e-30))
assert np.isclose(lhs,rhs,rtol=1e-10,atol=1e-10),(lhs,rhs)
pressure_rows=np.empty((p_reduced.size,core.size))
for index,column in enumerate(p_full):
    seed=np.zeros(state.size); seed[column]=psi["scale"]
    pressure_rows[index]=pressure_transpose(seed)
    if (index+1)%16==0:
        report["pressure_rows_completed"]=index+1
        save()
pressure_path=directory/"pressure.npz"
np.savez_compressed(pressure_path,rows=pressure_rows)
embedding_path=directory/"pressure-insertion.npz"
sparse.save_npz(embedding_path,pressure_map)
report.update(pressure_rows=reference(pressure_path),pressure_insertion=reference(embedding_path),
              pressure_row_mean_maximum=float(np.max(abs(np.mean(pressure_rows,axis=0)))),holdouts=[],phase="native_holdouts")
save()
for trial,tangent in enumerate([rng.normal(size=core.size),rng.normal(size=core.size),vector[core].real,vector[core].imag]):
    measured=apply(adapter,tangent)
    expected=local_matrix@tangent+pressure_map@(pressure_rows@tangent)
    error=float(np.linalg.norm(expected-measured)/np.linalg.norm(measured))
    report["holdouts"].append(dict(trial=trial,relative_error=error,maximum_absolute_error=float(np.max(abs(expected-measured)))))
    save()
    assert error<1e-10,error
layout_target=directory/"layout.npz"
np.savez_compressed(layout_target,state=state,inputs=inputs,core=core,p_reduced=p_reduced,
                    full_candidate=vector,locations=local_locations)
report.update(status="passed",phase="complete",layout_snapshot=reference(layout_target),
              scope="Sparse local Jacobian from 832 colored native JVPs with independent local holdouts, plus a rank-at-most-320 pressure insertion and pressure rows from native VJPs. Pressure derivatives are suppressed only in the decomposition component, while its primal remains identical. Random and saved-mode products are checked against the production reduced native operator. This verifies a fresh linearized representation at the corrected-domain production root. The original 1e-12 nonlinear state gate passes in production at this corrected-domain point. No eigenpair, stable branch, implicit sensitivity or global-model acceptance is certified here.")
save()
print(json.dumps(dict(seconds=report["seconds"],dimension=core.size,nonzeros=local_matrix.nnz,color_calls=report["color_calls"],vjp_calls=report["native_vjp_calls"],holdouts=report["holdouts"])))
