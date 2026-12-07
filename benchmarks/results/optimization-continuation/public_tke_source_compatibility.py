"""Check whether retained public JAX evidence still matches numerical sources."""

from pathlib import Path
import ast
import hashlib
import json
import time
import zipfile

root = Path(__file__).resolve().parent
output = root / "public-tke-source-compatibility.json"
assert not output.exists()
started = time.perf_counter()
rows = []
for name in ("positive-tke-public-full-step-gpu", "public-tke-annual-parity", "public-tke-regressions"):
    path = root / name / "result.json"
    report = json.loads(path.read_text())
    assert report["status"] == "passed"
    provenance = report["provenance"]
    physical = {name: digest for name, digest in provenance["source_sha256"].items() if name.startswith("veros/")}
    changed = [
        name for name, digest in physical.items() if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest
    ]
    assert set(changed) <= {"veros/core/operators.py"}, changed
    archive_path = Path(provenance["source_snapshot"])
    with zipfile.ZipFile(archive_path) as archive:
        for source, digest in provenance["source_sha256"].items():
            assert hashlib.sha256(archive.read(source)).hexdigest() == digest, source
        if changed:
            source = changed[0]
            before, after = (ast.parse(raw) for raw in (archive.read(source), Path(source).read_bytes()))
            function_name = "solve_tridiagonal_numpy"
            previous = [
                node for node in before.body if isinstance(node, ast.FunctionDef) and node.name == function_name
            ]
            current = [node for node in after.body if isinstance(node, ast.FunctionDef) and node.name == function_name]
            assert len(previous) == len(current) == 1
            assert ast.dump(previous[0]) != ast.dump(current[0])
            before.body.remove(previous[0])
            after.body.remove(current[0])
            assert ast.dump(before) == ast.dump(after), "Changes outside the NumPy-only TDMA function"
    rows.append(
        dict(
            parent=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
            archive=dict(path=str(archive_path), sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest()),
            physical_source_count=len(physical),
            changed_sources=changed,
            only_numpy_tdma_function_changed=bool(changed),
            jax_numerical_sources_compatible=True,
        )
    )
result = dict(
    status="passed",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    current_physical_source_sha256={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in physical},
    rows=rows,
    ocean_steps=0,
    seconds=time.perf_counter() - started,
    scope="Compare current Veros numerical sources with source-bound public GPU timestep, annual parity and "
    "regression evidence. Changed sources are confined by AST comparison to the NumPy-only TDMA function; "
    "the current regression batch covers its empty/singleton behavior. No full GPU repetition is needed "
    "solely for that NumPy change. This compatibility audit does not extend horizon or scientific scope.",
)
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status=result["status"], ocean_steps=0, parents=len(rows))))
