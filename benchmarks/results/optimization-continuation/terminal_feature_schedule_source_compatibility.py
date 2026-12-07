"""Bind terminal-adapter regressions to the retained full-horizon numerical map."""

from pathlib import Path
import ast
import hashlib
import json
import time
import zipfile

root = Path(__file__).resolve().parent
parents = [root / name / "result.json" for name in ("public-tke-terminal-objective", "terminal-feature-schedule-regressions")]
previous, regression = (json.loads(path.read_text()) for path in parents)
assert previous["status"] == regression["status"] == "passed"
output = root / "terminal-feature-schedule-source-compatibility.json"
assert not output.exists()
started = time.perf_counter()
sources = previous["provenance"]["source_sha256"]
required = {name for name in sources if name.startswith("veros/")} | {
    "benchmarks/ad_demos/research_ocean.py",
    "benchmarks/ad_demos/common.py",
    "benchmarks/ad_demos/matrix.py",
}
assert all(hashlib.sha256(Path(name).read_bytes()).hexdigest() == sources[name] for name in required)
for name, digest in regression["provenance"]["source_sha256"].items():
    if name.startswith("veros/") or name.startswith("benchmarks/ad_demos/") and not name.endswith("/triage.py"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
assert all(
    hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest for name, digest in regression["tests"].items()
)
changed = []
with zipfile.ZipFile(previous["provenance"]["source_snapshot"]) as archive:
    for name, digest in sources.items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest, name
    for name in ("research.py", "responses.py", "finite_response.py"):
        source = "benchmarks/ad_demos/" + name
        before, after = ast.parse(archive.read(source)), ast.parse(Path(source).read_bytes())
        if name == "research.py":
            targets = {
                "heat_loss": "response.terminal_feature(ocean.heat_index, scale=-1, offset=heat_baseline)",
                "initial_state_loss": "initial_response.terminal_feature(ocean.heat_index, scale=-1, offset=initial_baseline)",
                "constraint": "response.terminal_feature(ocean.amoc_index, scale=-1, offset=target)",
            }
            original = next(
                node for node in before.body if isinstance(node, ast.FunctionDef) and node.name == "perturbation"
            )
            updated = next(
                node for node in after.body if isinstance(node, ast.FunctionDef) and node.name == "perturbation"
            )

            def assignments(function):
                return {
                    node.targets[0].id: node
                    for node in ast.walk(function)
                    if isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in targets
                }

            old_assignments, new_assignments = assignments(original), assignments(updated)
            assert old_assignments.keys() == new_assignments.keys() == targets.keys()
            for target, call in targets.items():
                replacement = new_assignments[target].value
                assert isinstance(replacement, ast.IfExp)
                assert ast.unparse(replacement.test) == "response.kind == 'trajectory'"
                assert ast.unparse(replacement.body) == call
                assert ast.dump(replacement.orelse) == ast.dump(old_assignments[target].value)
                new_assignments[target].value = old_assignments[target].value
        elif name == "responses.py":
            cls = next(node for node in after.body if isinstance(node, ast.ClassDef) and node.name == "Response")
            cls.body = [
                node for node in cls.body if not isinstance(node, ast.FunctionDef) or node.name != "terminal_feature"
            ]
        else:
            after.body = [
                node for node in after.body if not isinstance(node, ast.ClassDef) or node.name != "TerminalFeature"
            ]
        assert ast.dump(before) == ast.dump(after), source
        changed.append(source)
report = dict(
    status="passed",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in parents],
    unchanged_numerical_sources={name: sources[name] for name in sorted(required)},
    adapter_changes=changed,
    current_adapter_source_sha256={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in changed},
    ocean_steps=0,
    seconds=time.perf_counter() - started,
    scope="The native model, control transforms, observations, original audit criteria and case definitions "
    "match the retained 3600-step terminal preflight. AST differences in the demo layer are confined to "
    "the terminal-feature adapter, its factory and the perturbation objective dispatch. Current native "
    "and recurrence regressions verify the adapter's products and single-forward traversal. Reuse the "
    "full-horizon derivative evidence; do not promote a complete scientific case or repeat the baseline "
    "solely to exercise the wrapper.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(status=report["status"], ocean_steps=0)))
