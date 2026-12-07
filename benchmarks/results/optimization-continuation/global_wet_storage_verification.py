"""Reconstruct refined wet support independently from preserved native geometry."""

from pathlib import Path
import hashlib
import json
import ast
from types import SimpleNamespace

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from veros.setups.global_4deg import GlobalFourDegreeSetup
from veros.variables import manifest_metadata, get_shape

root = Path(__file__).resolve().parent
output = root / "global-wet-storage-verification-current.json"
assert not output.exists()
paths = [root / name for name in (
    "global-wet-krylov-geometry-storage/result.json",
    "global-seasonal-saved-product-gpu-current/result.json",
    "geometry-trajectory-rollout-frontier/result.json",
    "global-adjustment-storage-preflight.json",
)]
measurement, coarse_report, fine_report, storage = [json.loads(path.read_text()) for path in paths]
assert measurement["status"] == "measured"
for name in ("veros/core/numerics.py", "veros/core/geometry.py", "benchmarks/ad_demos/geometry_reference.py", "benchmarks/ad_demos/grid_reference.py"):
    expected = measurement["provenance"]["source_sha256"][name]
    assert fine_report["provenance"]["source_sha256"][name] == expected
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected
assert measurement["config"].get("tke_policy", "default") == fine_report["config"].get("tke_policy", "default") == "default"
name = "benchmarks/ad_demos/research_ocean.py"
frozen = root / "geometry-trajectory-grid-final-scales/physics" / name
assert hashlib.sha256(frozen.read_bytes()).hexdigest() == fine_report["provenance"]["source_sha256"][name]
old, current = ast.parse(frozen.read_text()), ast.parse(Path(name).read_text())
cls = next(node for node in current.body if isinstance(node, ast.ClassDef) and node.name == "ResearchOcean")
method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
index = next(i for i, node in enumerate(method.body) if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "tke_policy" for target in node.targets))
policy = method.body[index:index+3]
assert [type(node) for node in policy] == [ast.Assign, ast.If, ast.If]
assert ast.unparse(policy[-1].test) == "tke_policy == 'positive_diffusion'"
del method.body[index:index+3]
assert ast.dump(old, include_attributes=False) == ast.dump(current, include_attributes=False)
coarse_record = coarse_report["restarts"][0]
fine_record = next(row for row in fine_report["snapshots"] if row["model"] == "fine" and row["role"] == "base")
coarse_geometry = next(row for row in fine_report["snapshots"] if row["model"] == "coarse" and row["role"] == "base")
for record in (coarse_record, fine_record, coarse_geometry):
    assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
with np.load(coarse_record["path"]) as data:
    baseline_depth = data["ht"]
with np.load(coarse_geometry["path"]) as data:
    fitted_depth = data["ht"]
with np.load(fine_record["path"]) as data:
    zw = data["zw"]
    expected_masks = {name: data[name] for name in ("maskT", "maskU", "maskV", "maskW", "maskZ")}


def cyclic(values):
    values = values.copy()
    values[:2] = values[-4:-2]
    values[-2:] = values[2:4]
    return values


def masks(depth):
    depth = np.pad(np.repeat(np.repeat(depth[2:-2, 2:-2], 2, axis=0), 2, axis=1), 2, mode="edge")
    count = np.sum(depth[..., None] > -zw, axis=-1)
    bottom = np.where(depth > 0, zw.size-count+1, 0)
    bottom[:, :2] = bottom[:, -2:] = 0
    bottom = cyclic(bottom)
    tracer = cyclic((bottom[..., None] > 0) & (bottom[..., None]-1 <= np.arange(zw.size)))
    u, v, w, z = [tracer.copy() for _ in range(4)]
    u[:-1] = tracer[:-1] & tracer[1:]
    v[:, :-1] = tracer[:, :-1] & tracer[:, 1:]
    w[:, :, :-1] = tracer[:, :, :-1] & tracer[:, :, 1:]
    z[:-1, :-1] = tracer[:-1, :-1] & tracer[:-1, 1:] & tracer[1:, :-1]
    return dict(maskT=tracer, maskU=cyclic(u), maskV=cyclic(v), maskW=w, maskZ=cyclic(z))


for name, value in masks(fitted_depth).items():
    np.testing.assert_array_equal(value, expected_masks[name])
simulation = GlobalFourDegreeSetup()
state = simulation.state
with state.settings.unlock():
    simulation.set_parameter(state)
    state.settings.update(enable_partial_cells=True, enable_streamfunction=False, enable_neutral_nonstable_zero_slope=True)
    for name in ("nx", "ny", "nz"):
        setattr(state.settings, name, getattr(state.settings, name)*2)
metadata = manifest_metadata(state.var_meta, state.settings)
geometry = SimpleNamespace(**masks(baseline_depth))
rows = []
for row in storage["fine_fields"]:
    meta = metadata[row["name"]]
    shape = get_shape(state.dimensions, meta.dims, local=False)
    mask = meta.get_mask(state.settings, geometry)
    if mask is None:
        active = row["coordinates"]
    else:
        support = np.broadcast_to(mask.reshape(mask.shape+(1,)*(len(shape)-mask.ndim)), shape)
        if len(meta.dims) >= 2 and meta.dims[0] in ("xt", "xu") and meta.dims[1] in ("yt", "yu"):
            support = support[2:-2, 2:-2]
        assert support.size == row["coordinates"]
        active = int(np.count_nonzero(support))
    rows.append(dict(name=row["name"], active=active, full=row["coordinates"]))
assert sum(row["active"] for row in rows) == measurement["grids"][1]["active_coordinates"] == 9720256
assert 121*sum(row["active"] for row in rows)*8 == measurement["grids"][1]["wet_basis_bytes"]
write_result(output, dict(status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths], snapshots=[coarse_record, fine_record, coarse_geometry], fields=rows, active_coordinates=9720256, wet_basis_bytes=9409207808, new_ocean_steps=0, completed_case=False, scope="Independent NumPy topology reconstruction matches every mask in the preserved complete refined trajectory state. Using the same fixed refined grid and the baseline saved native depth independently reproduces the geometry-only native fine-support count. No refined remap, derivative, root or solver-memory acceptance is implied."))
