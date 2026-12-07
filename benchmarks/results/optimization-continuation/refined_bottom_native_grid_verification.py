"""Check the offline refined-face reconstruction against native grid routines."""

from pathlib import Path
import ast
import hashlib
import json
from types import SimpleNamespace
import zipfile

from benchmarks.ad_demos.baseline import configure
configure("cpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.grid_reference import refined_vertical_widths
from veros.core.numerics import u_centered_grid

root = Path(__file__).resolve().parent
parent_path = root / "geometry-refined-bottom-survey.json"
output = root / "refined-bottom-native-grid-verification.json"
assert not output.exists()
parent = json.loads(parent_path.read_text())
source_parent = json.loads(Path(parent["parent"]["path"]).read_text())
assert hashlib.sha256(Path(parent["parent"]["path"]).read_bytes()).hexdigest() == parent["parent"]["sha256"]
for name, digest in parent["source_sha256"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
with zipfile.ZipFile(source_parent["provenance"]["source_snapshot"]) as archive:
    tree = ast.parse(archive.read("veros/setups/global_4deg/global_4deg.py"))
set_grid = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "set_grid")
assignment = next(node for node in set_grid.body if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "ddz" for target in node.targets))
widths = jnp.asarray(ast.literal_eval(assignment.value.args[0]))[::-1]
spacing, _, _ = u_centered_grid(widths, jnp.zeros_like(widths), jnp.zeros_like(widths), jnp.zeros_like(widths))
fine_widths = refined_vertical_widths(SimpleNamespace(dzt=widths, dzw=spacing), 2)
_, _, faces = u_centered_grid(fine_widths, jnp.zeros_like(fine_widths), jnp.zeros_like(fine_widths), jnp.zeros_like(fine_widths))
faces -= faces[-1]
assert np.array_equal(fine_widths, parent["fine_widths"])
assert np.array_equal(faces, parent["fine_faces"])
report = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    native_fine_widths_bitwise_equal=True, native_fine_faces_bitwise_equal=True,
    new_ocean_steps=0, completed_case=False,
    scope="Native one-dimensional grid and refinement routines reproduce all offline survey widths and faces "
          "bitwise. No three-dimensional refined setup, remapping, timestep or derivative is evaluated.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print("Verified all thirty native refined widths and faces bitwise")
