"""Survey refined bottom indices from saved coarse initial geometry arrays."""

from pathlib import Path
import ast
import hashlib
import json
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
parent_path = root / "geometry-grid-initial-product/result.json"
parent = json.loads(parent_path.read_text())
output = root / "geometry-refined-bottom-survey.json"
assert not output.exists() and parent["status"] == "measured"
with zipfile.ZipFile(parent["provenance"]["source_snapshot"]) as archive:
    sources = {}
    for name in ("veros/setups/global_4deg/global_4deg.py", "veros/core/numerics.py",
                 "benchmarks/ad_demos/grid_reference.py", "benchmarks/ad_demos/geometry_reference.py"):
        content = archive.read(name)
        assert hashlib.sha256(content).hexdigest() == parent["provenance"]["source_sha256"][name]
        sources[name] = content
    setup = ast.parse(sources["veros/setups/global_4deg/global_4deg.py"])
    set_grid = next(node for node in ast.walk(setup) if isinstance(node, ast.FunctionDef) and node.name == "set_grid")
    assignment = next(node for node in set_grid.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "ddz" for target in node.targets))
    original_widths = np.array(ast.literal_eval(assignment.value.args[0]))[::-1]


def grid(widths):
    faces = np.concatenate(([0.0], np.cumsum(widths[1:])))
    centres = np.concatenate(([-0.5 * widths[0]], 2 * faces[:-1]))
    signs = np.ones_like(centres)
    signs[::2] = -1
    centres = signs * np.cumsum(signs * centres)
    spacing = np.concatenate((np.diff(centres), [2 * widths[-1] - (centres[-1] - centres[-2])]))
    return spacing, faces - faces[-1]


base_spacing, _ = grid(original_widths)
spacing = np.repeat(original_widths / 2, 2)
spacing[1::2] = base_spacing / 2
fine_widths = np.concatenate((spacing[:1], (spacing[:-1] + spacing[1:]) / 2))
_, fine_faces = grid(fine_widths)
assert fine_faces.size == 30 and np.all(fine_widths > 0)


def bottom(arrays, prefix):
    depth = np.sum(arrays[prefix + "hfacT"][2:-2, 2:-2] * arrays[prefix + "dzt"], axis=-1)
    count = np.sum(depth[..., None] > -fine_faces, axis=-1)
    indices = np.where(depth > 0, fine_faces.size - count + 1, 0)
    distance = float(np.min(abs(depth[depth > 0, None] + fine_faces)))
    return indices, distance


reference = parent["initial_jvp"]
assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
with np.load(reference["path"]) as arrays:
    baseline, baseline_distance = bottom(arrays, "value_")
rows = []
for sample in parent["samples"]:
    reference = sample["arrays"]
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
    with np.load(reference["path"]) as arrays:
        for label in ("plus", "minus"):
            indices, distance = bottom(arrays, label + "_")
            rows.append(dict(epsilon=sample["epsilon"], side=label,
                             changed_parent_columns=int(np.count_nonzero(indices != baseline)),
                             changed_fine_interior_columns=int(np.count_nonzero(indices != baseline)) * 4,
                             minimum_distance_to_fixed_fine_face=distance))
report = dict(
    status="measured", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    source_sha256={name: hashlib.sha256(content).hexdigest() for name, content in sources.items()},
    fine_widths=fine_widths.tolist(), fine_faces=fine_faces.tolist(),
    baseline_minimum_distance_to_fixed_fine_face=baseline_distance,
    samples=rows, new_ocean_steps=0, completed_case=False,
    scope="Reconstruct the fixed refined vertical grid and its initial bottom-index rule with NumPy from "
          "archived setup widths, native grid formulas and saved coarse hfacT/dzt arrays. Horizontal child "
          "columns repeat their parent four times. This is an offline bottom-index survey, not native fine "
          "setup execution or validation of the refined remapping or thirty-day derivative.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print("Refined initial bottom-index survey", rows)
