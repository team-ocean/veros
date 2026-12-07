"""Check whether the coastal work correction applies to the saved M1 grid."""

import ast
import hashlib
import json
from pathlib import Path
import time
import zipfile
import numpy as np

root = Path(__file__).parent
path = root / "coastal-projection-scope.json"
assert not path.exists()
started = time.perf_counter()
parent = root / "tke-error-attribution.json"
prior = json.loads(parent.read_text())
reference = prior["snapshot"]
snapshot = Path(reference["path"])
assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == reference["sha256"]
frontier = json.loads(Path(prior["parent"]["path"]).read_text())
with zipfile.ZipFile(frontier["provenance"]["source_snapshot"]) as archive:
    old = archive.read("veros/core/diffusion.py").decode()
current_path = Path("veros/core/diffusion.py")
current = current_path.read_text()
def projection(source):
    node = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
                and node.name == "dissipation_on_wgrid")
    return ast.get_source_segment(source, node)
with np.load(snapshot) as data:
    bottom = data["kbot"]
    levels = data["maskT"].shape[-1]
    changed = bottom == levels
    factor = np.where(changed, 2 * data["dzt"][-1] / data["dzw"][-1], 1)
    assert np.array_equal(factor, np.ones_like(factor))
    i, j, k = prior["groups"][-1]["max_output_index"]
    hotspot = dict(interior_index=[i, j, k], bottom_index=int(bottom[i + 2, j + 2]))
    result = dict(status="measured", seconds=time.perf_counter() - started,
                  parent=dict(path=str(parent.resolve()), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
                  snapshot=reference, one_layer_columns=int(np.sum(changed)),
                  interior_one_layer_columns=int(np.sum(changed[2:-2, 2:-2])), levels=levels,
                  surface_factor_is_identically_one=True, tke_amplification_hotspot=hotspot,
                  original_projection=projection(old), current_projection=projection(current),
                  current_source_sha256=hashlib.sha256(current_path.read_bytes()).hexdigest(),
                  producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  new_ocean_operator_calls=0,
                  scope="The new single-wet-layer projection factor is identically one on the saved fixed-topology M1 global grid, including halos. This correction alone does not alter that grid's projection or supply a ten-year derivative remedy. Other code changes and trajectory roundoff are outside this check.")
path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: result[key] for key in ("seconds", "one_layer_columns", "tke_amplification_hotspot")}))
