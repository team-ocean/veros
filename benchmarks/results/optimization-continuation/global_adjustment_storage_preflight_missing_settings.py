"""Count configured Krylov storage from native metadata without ocean steps."""

from pathlib import Path
import ast
import hashlib
import inspect
import json
import time

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import numpy as np
import psutil
from scipy.sparse.linalg import gmres
from benchmarks.ad_demos.__main__ import write_result
from veros.state import get_default_state
from veros.variables import manifest_metadata, get_shape

root = Path(__file__).resolve().parent
output = root / "global-adjustment-storage-preflight.json"
assert not output.exists()
started = time.perf_counter()
parent_path = root / "geometry-equilibrium-current/result.json"
parent = json.loads(parent_path.read_text())
native_path = root / "geometry-equilibrium-current/progress.json"
native = json.loads(native_path.read_text())
settings = parent["metrics"]["model_settings"]
assert settings["enable_partial_cells"] and not settings["enable_streamfunction"]


def count(refinement):
    state = get_default_state()
    with state.settings.unlock():
        state.settings.update(settings)
        for name in ("nx", "ny", "nz"):
            setattr(state.settings, name, settings[name] * refinement)
    fields = []
    for name, meta in manifest_metadata(state.var_meta, state.settings).items():
        if name in ("time", "rho", "Nsqr", "Hd", "int_drhodT", "int_drhodS"):
            continue
        if name == "dHd" and not settings["enable_conserve_energy"] or name == "K_diss_v" and not settings["enable_tke"]:
            continue
        if not (meta.active and meta.time_dependent and meta.write_to_restart):
            continue
        if not np.issubdtype(np.dtype(meta.dtype or parent["dtype"]), np.floating):
            continue
        shape = get_shape(state.dimensions, meta.dims, include_ghosts=False, local=False)
        fields.append(dict(name=name, dimensions=meta.dims, coordinates=int(np.prod(shape))))
    return sum(row["coordinates"] for row in fields), fields


coarse, coarse_fields = count(1)
fine, fine_fields = count(2)
assert coarse == native["engines"][0]["state_size"] == 2332800
program = ast.parse(Path("veros/adjustment.py").read_text())
function = next(node for node in ast.walk(program) if isinstance(node, ast.FunctionDef) and node.name == "linear_solve")
calls = [node for node in ast.walk(function) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "gmres"]
assert all(next(keyword.value.value for keyword in node.keywords if keyword.arg == "restart") == 120 for node in calls)
restart, itemsize = 120, np.dtype(parent["dtype"]).itemsize
physical_ram = psutil.virtual_memory().total
gmres_source = Path(inspect.getsourcefile(gmres))
assert "v = np.empty([restart+1, n]" in inspect.getsource(gmres)
write_result(output, dict(
    status="measured",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    evidence=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (parent_path, native_path, Path("veros/adjustment.py"), Path("veros/ocean_response.py"), Path("veros/variables.py"), gmres_source)],
    coarse_coordinates=coarse, fine_coordinates=fine,
    coarse_fields=coarse_fields, fine_fields=fine_fields,
    restart=restart, itemsize=itemsize,
    coarse_basis_bytes=(restart + 1) * coarse * itemsize,
    fine_basis_bytes=(restart + 1) * fine * itemsize,
    physical_ram_bytes=physical_ram,
    fine_full_basis_exceeds_physical_ram=(restart + 1) * fine * itemsize > physical_ram,
    new_ocean_steps=0, allocated_state_vectors=0, completed_case=False,
    scope="Exact coordinate and full-restart basis capacity bound for the current partial-cell default "
    "physics, verified against the measured coarse count. It excludes model carries, products and "
    "executables. An early solve or a different bounded-memory method may avoid touching the full "
    "basis. This is not an observed fine-grid OOM, a nonexistence proof or case acceptance.",
    seconds=time.perf_counter() - started,
))
