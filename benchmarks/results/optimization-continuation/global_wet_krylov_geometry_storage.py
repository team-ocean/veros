"""Count actual coarse and refined wet Krylov coordinates without ocean steps."""

from pathlib import Path
import hashlib
import json
import time

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import gc
import jax
import jax.numpy as jnp
import numpy as np
import psutil
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.geometry_reference import RefinedGeometry
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.ocean_response import PrognosticCoordinates

root = Path(__file__).resolve().parent
directory = root / "global-wet-krylov-geometry-storage"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
parent_path = root / "geometry-equilibrium-current/result.json"
parent = json.loads(parent_path.read_text())
config = dict(parent["config"], artifact_directory=str(directory))
started = time.perf_counter()
report = dict(status="running", config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()), provenance=collect(config, source_directory=directory / "sources"), grids=[], new_ocean_steps=0, allocated_prognostic_vectors=0, completed_case=False)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
ocean = ResearchOcean(config, CASES["geometry_equilibrium"])
carry, _ = ocean.controls(jnp.zeros(16))
report["phase"] = "refined_setup"
save()
jax.clear_caches()
gc.collect()
reference = RefinedGeometry(ocean, 2)
report["phase"] = "geometry_only"
save()
jax.clear_caches()
gc.collect()
# Reproduce the geometry prefix of RefinedGeometry.initial without remapping fields.
from veros.core.numerics import calc_topo_kernel
from veros.core.geometry import bathymetry_geometry
from veros.routines import tracing_context
source, target = carry.variables, reference.template.variables
depth = reference.horizontal(source.ht)
count = jnp.sum(depth[..., None] > -target.zw, axis=-1)
bottom = jnp.where(depth > 0, target.maskT.shape[2] - count + 1, 0).astype(target.kbot.dtype)
fine = reference.prepared.replace_variables(reference.template, kbot=bottom)
with tracing_context():
    fields = calc_topo_kernel(reference.prepared._make_state(fine.variables))
    fine = reference.prepared.replace_variables(fine, **fields._asdict())
    fields = bathymetry_geometry(reference.prepared._make_state(fine.variables), depth)
fine = reference.prepared.replace_variables(fine, **fields._asdict())
report["phase"] = "count_support"
save()
for label, prepared, state in (("coarse", ocean.prepared, carry), ("fine", reference.prepared, fine)):
    coordinates = PrognosticCoordinates(prepared, state)
    active = int(np.count_nonzero(coordinates.active_mask(state)))
    report["grids"].append(dict(grid=label, full_coordinates=coordinates.size, active_coordinates=active, omitted_coordinates=coordinates.size-active, full_basis_bytes=121*coordinates.size*8, wet_basis_bytes=121*active*8))
    save()
assert report["grids"][0]["full_coordinates"] == 2332800
assert report["grids"][0]["active_coordinates"] == 1204607
assert report["grids"][1]["full_coordinates"] == 18619200
report.update(status="measured", physical_memory_bytes=psutil.virtual_memory().total, scope="Exact support of the native coarse and independently refined geometries at zero controls. Execute the native geometry prefix of the reference initial map, omitting field remapping and ocean steps. Basis capacity excludes all other state, executable and solver memory; this is not a measured fine solve or a case acceptance.")
save()
