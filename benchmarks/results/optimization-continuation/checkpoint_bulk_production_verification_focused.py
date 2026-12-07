"""Bind a production transfer-only change to the measured native prototype."""

from pathlib import Path
import ast
import hashlib
import json
import contextlib
import pytest
import sys
import time
import traceback
import zipfile

root = Path(__file__).resolve().parent
directory = root / "checkpoint-bulk-production-verification-focused"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
paths = [root / name for name in ("checkpoint-bulk-transfer-pilot-gpu/result.json", "checkpoint-bulk-native-adjoint-gpu/result.json")]
pilot, native = [json.loads(path.read_text()) for path in paths]
started = time.perf_counter()
report = dict(status="running", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths], new_ocean_steps=0, completed_case=False)


def save():
    report["seconds"] = time.perf_counter()-started
    output.write_text(json.dumps(report, indent=2)+"\n")


save()
try:
    assert pilot["status"] == native["status"] == "measured"
    assert len(native["measurements"]) == 8 and all(row["bitwise_equal"] for row in native["measurements"])
    assert native["native_speedup"] > 1
    name = "veros/checkpointing.py"
    with zipfile.ZipFile(pilot["provenance"]["source_snapshot"]) as archive:
        before = archive.read(name)
    assert hashlib.sha256(before).hexdigest() == pilot["checkpoint_source"]["sha256"] == native["provenance"]["source_sha256"][name]
    after = Path(name).read_bytes()
    old, current = ast.parse(before), ast.parse(after)
    current_class = next(node for node in current.body if isinstance(node, ast.ClassDef) and node.name == "CheckpointStore")
    prototype_record = pilot["prototype"]
    prototype_bytes = Path(prototype_record["path"]).read_bytes()
    assert hashlib.sha256(prototype_bytes).hexdigest() == prototype_record["sha256"]
    prototype = ast.parse(prototype_bytes).body[0]
    prototype.name = "CheckpointStore"
    assert ast.dump(prototype, include_attributes=False) == ast.dump(current_class, include_attributes=False)
    replacements = {
        "[np.array(leaf, copy=True) for leaf in jax.device_get(leaves)]": "[np.array(jax.device_get(leaf), copy=True) for leaf in leaves]",
        "jax.device_put(data)": "[jax.device_put(leaf) for leaf in data]",
    }
    changed = 0
    for node in ast.walk(current_class):
        if isinstance(node, ast.Assign) and ast.unparse(node.value) in replacements:
            node.value = ast.parse(replacements[ast.unparse(node.value)], mode="eval").body
            changed += 1
    assert changed == 2
    assert ast.dump(old, include_attributes=False) == ast.dump(current, include_attributes=False)
    report["only_two_transfer_assignments_changed"] = True
    report["production_class_matches_native_prototype"] = True
    for label, contents in (("before", before), ("after", after)):
        path = directory / f"checkpointing-{label}.py"
        path.write_bytes(contents)
        report[label+"_source"] = dict(path=str(path), sha256=hashlib.sha256(contents).hexdigest())
    save()
    log = directory / "checkpointing-tests.log"
    from benchmarks.ad_demos.baseline import configure
    configure("cpu")
    command = [sys.executable, "-m", "pytest", "--backend=jax", "-q", "test/checkpointing_test.py", "-k", "not veros_checkpointed_gradient"]
    with log.open("w") as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        returncode = int(pytest.main(command[3:]))
    report["regressions"] = dict(command=command, returncode=returncode, runner="pytest.main", log=dict(path=str(log), sha256=hashlib.sha256(log.read_bytes()).hexdigest()))
    save()
    assert returncode == 0, "Checkpointing regressions failed"
    report.update(status="passed", native_bitwise_parity_verified=True, measured_native_speedup=native["native_speedup"], scope="The complete production module differs from the measured original by exactly the two batched RAM transfer assignments. Its class AST equals the isolated prototype that produced eight bitwise-identical native full endpoint/physical-gradient/control-gradient runs. Focused CPU storage, replay, terminal-cotangent, recorded-input and budget regressions pass on the production class. The two CPU ocean-physics tests are excluded here; unchanged native arithmetic is covered by the eight complete paired GPU ocean adjoints. The earlier full CPU module stopped at the host reserve without a failed assertion. The measured performance scope is the 120-day native benchmark; no 3600-day timing or physical-model change is claimed.")
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
