"""Count exact wet support in the saved native partial-cell state space."""

from pathlib import Path
import hashlib
import json
from types import SimpleNamespace

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from veros.setups.global_4deg import GlobalFourDegreeSetup
from veros.variables import manifest_metadata, get_shape

root = Path(__file__).resolve().parent
output = root / "global-active-coordinate-count.json"
assert not output.exists()
parent_path = root / "global-seasonal-saved-product-gpu-current/result.json"
storage_path = root / "global-adjustment-storage-preflight.json"
parent, storage = [json.loads(path.read_text()) for path in (parent_path, storage_path)]
assert parent["status"] == "measured"
record = parent["restarts"][0]
path = Path(record["path"])
assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
with np.load(path) as archive:
    masks = SimpleNamespace(**{name: archive[name] for name in archive.files if name.startswith("mask") or name == "isle_boundary_mask"})
simulation = GlobalFourDegreeSetup()
state = simulation.state
with state.settings.unlock():
    simulation.set_parameter(state)
    state.settings.update(enable_partial_cells=True, enable_streamfunction=False, enable_neutral_nonstable_zero_slope=True)
metadata = manifest_metadata(state.var_meta, state.settings)
rows = []
for row in storage["coarse_fields"]:
    name = row["name"]
    meta = metadata[name]
    shape = get_shape(state.dimensions, meta.dims, local=False)
    mask = meta.get_mask(state.settings, masks)
    if mask is None:
        active = row["coordinates"]
    else:
        support = np.broadcast_to(mask.reshape(mask.shape + (1,) * (len(shape) - mask.ndim)), shape)
        if len(meta.dims) >= 2 and meta.dims[0] in ("xt", "xu") and meta.dims[1] in ("yt", "yu"):
            support = support[2:-2, 2:-2]
        assert support.size == row["coordinates"]
        active = int(np.count_nonzero(support))
    rows.append(dict(name=name, full=row["coordinates"], active=active))
full, active = sum(row["full"] for row in rows), sum(row["active"] for row in rows)
assert full == storage["coarse_coordinates"]
write_result(output, dict(
    status="measured", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (parent_path, storage_path)],
    geometry_snapshot=record, fields=rows, full_coordinates=full, active_coordinates=active,
    inactive_coordinates=full-active, full_basis_bytes=121*full*8, active_basis_bytes=121*active*8,
    reduction_fraction=1-active/full, new_ocean_steps=0, allocated_state_vectors=0, completed_case=False,
    scope="Exact support counts at the saved physical geometry. Native partial-cell pack/unpack "
    "project dry coordinates to zero, suggesting a storage reduction. No reduced solver, native "
    "zero-complement certificate, fine-grid support count or case acceptance is supplied here.",
))
