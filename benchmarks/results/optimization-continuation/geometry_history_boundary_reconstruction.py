"""Decode the effective post-Adams-Bashforth cotangent from saved histories."""

from pathlib import Path
import ast
import hashlib
import json
import time

import numpy as np

root = Path(__file__).resolve().parent
output = root / "geometry-history-boundary-reconstruction.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=str(path), sha256=digest)


names = (
    "geometry-inverse-transpose-localization-gpu/result.json",
    "geometry-native-step-backend-opt0-reverse-released-gpu/result.json",
    "geometry-native-step-checkpoint-reverse-reserve-gpu/result.json",
    "geometry-native-post-momentum-capture-gpu/result.json",
    "geometry-numpy-history-probe-guard.json",
)
local, good, bad, capture, stopped = [json.loads((root/name).read_text()) for name in names]
assert stopped["status"] == "resource_stop" and stopped["stop_reason"] == "process_memory_limit"
assert all(report["status"] == "measured" for report in (local, good, bad, capture))
for name in ("veros/core/thermodynamics.py", "veros/settings.py", "veros/setups/global_4deg/global_4deg.py"):
    assert ref(name)["sha256"] == local["provenance"]["source_sha256"][name]

source = Path("veros/core/thermodynamics.py")
tree = ast.parse(source.read_text())
previous_reads = []
for node in ast.walk(tree):
    if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Attribute):
        continue
    if node.value.attr not in ("dtemp", "dsalt"):
        continue
    if any(isinstance(part, ast.Attribute) and part.attr == "taum1" for part in ast.walk(node.slice)):
        previous_reads.append(ast.unparse(node))
assert sorted(previous_reads) == ["vs.dsalt[:, :, :, vs.taum1]", "vs.dtemp[:, :, :, vs.taum1]"]
updates = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "advect_temp_salt_enthalpy")
statements = [node for node in updates.body if isinstance(node, ast.Assign) and any(
    isinstance(target, ast.Attribute) and target.attr in ("temp", "salt") for target in node.targets
)]
assert len(statements) == 2
for statement in statements:
    assert "settings.dt_tracer" in ast.unparse(statement)
    assert "(0.5 + settings.AB_eps)" in ast.unparse(statement)
    assert "vs.maskT" in ast.unparse(statement)

seed = next(row["arrays"] for row in local["windows"] if row["start"] == 0)
snapshot = next(row["arrays"] for row in capture["snapshots"] if row["label"] == "baseline")
good_arrays, bad_arrays = good["modes"][0]["gradient"], bad["modes"][0]["gradient"]
for item in (seed, snapshot, good_arrays, bad_arrays):
    assert ref(item["path"])["sha256"] == item["sha256"]
dt = 86400.0
ab_eps = 0.1
# These values are literal settings in the source-bound setup and settings table.
assert "settings.dt_tracer = 86400.0" in Path("veros/setups/global_4deg/global_4deg.py").read_text()
assert '"AB_eps": Setting(0.1,' in Path("veros/settings.py").read_text()
coefficient = -(0.5 + ab_eps) * dt
rows = []
with np.load(seed["path"]) as s, np.load(snapshot["path"]) as state, np.load(good_arrays["path"]) as a, np.load(bad_arrays["path"]) as b:
    assert int(state["taum1"]) == 0 and int(state["tau"]) == 1
    for field, index in (("dtemp", (87,29,5,0)), ("dsalt", (82,33,12,0))):
        assert state["maskT"][index[:3]]
        direct = float(s["terminal_" + field][index])
        good_value, bad_value = float(a[field][index]), float(b[field][index])
        good_boundary = (good_value - direct) / coefficient
        bad_boundary = (bad_value - direct) / coefficient
        assert np.isclose(direct + coefficient*good_boundary, good_value, rtol=1e-15, atol=1e-14)
        assert np.isclose(direct + coefficient*bad_boundary, bad_value, rtol=1e-15, atol=1e-14)
        assert not np.isclose(good_value, bad_value, rtol=1e-5, atol=1e-9)
        rows.append(dict(field=field, index=list(index), terminal_identity_seed=direct,
                         original_history_gradient=bad_value, backend_opt0_history_gradient=good_value,
                         original_effective_boundary_cotangent=bad_boundary,
                         backend_opt0_effective_boundary_cotangent=good_boundary,
                         effective_boundary_difference=bad_boundary-good_boundary))
report = dict(status="passed", producer=ref(__file__), parents=[ref(root/name) for name in names],
              sources=[ref(name) for name in (source, "veros/settings.py", "veros/setups/global_4deg/global_4deg.py")],
              previous_history_reads=previous_reads, dt_tracer=dt, ab_eps=ab_eps,
              history_coefficient=coefficient, samples=rows, new_ocean_steps=0,
              independent_history_finite_differences_available=False, production_remedy_adopted=False,
              scope="The tendency histories enter the native thermodynamic update through a linear Adams-Bashforth term plus their retained identity outputs. Saved reverse executions therefore imply different effective cotangents at that boundary, narrowing the next comparison to the thermodynamic suffix. This algebra neither identifies the responsible numerical transformation nor independently validates either history gradient. Earlier reverse execution can still alter later arithmetic. The attempted independent NumPy suffix is resource-stopped before a baseline or FD result.",
              seconds=time.perf_counter()-started)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(rows))
