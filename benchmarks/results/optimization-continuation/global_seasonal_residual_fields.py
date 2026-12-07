"""Locate the unresolved annual native residual using preserved full states."""

from pathlib import Path
import ast
import hashlib
import json
from types import SimpleNamespace

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from veros.setups.global_4deg import GlobalFourDegreeSetup
from veros.variables import manifest_metadata

root = Path(__file__).resolve().parent
output = root / "global-seasonal-residual-fields.json"
assert not output.exists()
paths = [root / name for name in ("geometry-seasonal-current/progress.json", "global-seasonal-saved-product-gpu-current/result.json", "global-adjustment-storage-preflight.json")]
progress, profile, storage = [json.loads(path.read_text()) for path in paths]
record = progress["engines"][0]["root_checkpoint"]
final_record = profile["restarts"][-1]
for ref in (record, final_record):
    assert hashlib.sha256(Path(ref["path"]).read_bytes()).hexdigest() == ref["sha256"]
with np.load(record["path"]) as archive:
    x, mapped = archive["state"], archive["mapped"]
with np.load(Path(final_record["path"]).with_name("product.npz")) as archive:
    gpu_mapped, product, direction = archive["value"], archive["product"], archive["direction"]
with np.load(final_record["path"]) as archive:
    fields = {name: archive[name] for name in archive.files if not name.startswith("tangent_")}
simulation = GlobalFourDegreeSetup()
state = simulation.state
with state.settings.unlock():
    simulation.set_parameter(state)
    state.settings.update(enable_partial_cells=True, enable_streamfunction=False, enable_neutral_nonstable_zero_slope=True)
metadata = manifest_metadata(state.var_meta, state.settings)
constructor = next(node for node in ast.walk(ast.parse(Path("veros/ocean_response.py").read_text())) if isinstance(node, ast.ClassDef) and node.name == "PrognosticCoordinates")
method = next(node for node in constructor.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
assignment = next(node for node in method.body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "scales" for target in node.targets))
scales = eval(compile(ast.Expression(assignment.value), "native-coordinate-scales", "eval"), dict(dt=state.settings.dt_tracer, settings=state.settings))
variables = SimpleNamespace(**fields)
rows, offset = [], 0
order = np.array([fields[name] for name in ("tau", "taum1", "taup1")])
for item in storage["coarse_fields"]:
    name, count = item["name"], item["coordinates"]
    scale = scales.get(name, 1.0)
    meta = metadata[name]
    physical = fields[name]
    if "timesteps" in meta.dims:
        physical = np.take(physical, order, axis=meta.dims.index("timesteps"))
    mask = meta.get_mask(state.settings, variables)
    if mask is not None:
        physical = physical * mask.reshape(mask.shape+(1,)*(physical.ndim-mask.ndim))
    physical = physical[2:-2, 2:-2]
    assert physical.size == count
    actual = gpu_mapped[offset:offset+count]
    if name != "psi":
        np.testing.assert_allclose(physical.reshape(-1)/scale, actual, rtol=1e-12, atol=1e-12)
    residual = mapped[offset:offset+count]-x[offset:offset+count]
    row = dict(field=name, coordinates=count, physical_scale=scale, scaled_residual_maximum=float(np.max(abs(residual))), physical_residual_maximum=float(np.max(abs(residual))*scale), native_product_maximum=float(np.max(abs(product[offset:offset+count]))), packing_verified=name != "psi")
    rows.append(row)
    offset += count
assert offset == x.size == 2332800
assert max(row["scaled_residual_maximum"] for row in rows) == progress["engines"][0]["maps"][-1]["residual"]
write_result(output, dict(status="measured", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths], snapshots=[record, final_record], fields=rows, direction_norm=float(np.linalg.norm(direction)), product_norm=float(np.linalg.norm(product)), new_ocean_steps=0, completed_case=False, scope="Partition the actual saved full annual root residual and native product by the production coordinate scales. Independently verify each partition against the complete native endpoint, except psi whose connected-basin gauge normalization is not reconstructed. This diagnoses the initial warm state, not a converged root, spectrum or derivative-acceptance gate."))
