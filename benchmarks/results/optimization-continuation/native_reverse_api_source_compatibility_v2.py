"""Bind the optional reverse compilation API to unchanged numerical expressions."""

from pathlib import Path
import ast
import copy
import hashlib
import json
import zipfile

root = Path(__file__).resolve().parent
output = root / "native-reverse-api-source-compatibility-v2.json"
assert not output.exists()
parent_path = root / "geometry-inverse-selective-backend-opt0-composition-gpu/result.json"
parent = json.loads(parent_path.read_text())
assert parent["status"] == "measured" and parent["scoped_composition_passes"]


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def without_docs(tree):
    tree = copy.deepcopy(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body.pop(0)
    return ast.dump(tree)


archive_path = Path(parent["provenance"]["source_snapshot"])
changes = []
changed_names = ("veros/checkpointing.py", "benchmarks/ad_demos/finite_response.py", "benchmarks/ad_demos/__main__.py")
with zipfile.ZipFile(archive_path) as archive:
    for name in changed_names:
        raw = archive.read(name)
        assert hashlib.sha256(raw).hexdigest() == parent["provenance"]["source_sha256"][name]
        before = ast.parse(raw)
        after = ast.parse(Path(name).read_text())
        restored = copy.deepcopy(after)
        if name == "veros/checkpointing.py":
            old_store = next(node for node in before.body if isinstance(node, ast.ClassDef) and node.name == "CheckpointStore")
            new_store = next(node for node in after.body if isinstance(node, ast.ClassDef) and node.name == "CheckpointStore")
            assert ast.dump(old_store) == ast.dump(new_store)
            cls = next(node for node in restored.body if isinstance(node, ast.ClassDef) and node.name == "CheckpointedIntegrator")
            init = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
            index = next(i for i, arg in enumerate(init.args.kwonlyargs) if arg.arg == "reverse_compiler_options")
            assert isinstance(init.args.kw_defaults[index], ast.Constant) and init.args.kw_defaults[index].value is None
            init.args.kwonlyargs.pop(index)
            init.args.kw_defaults.pop(index)
            init.body = [node for node in init.body if not (isinstance(node, ast.Assign) and any(ast.unparse(target) == "self.reverse_compiler_options" for target in node.targets))]
            for node in ast.walk(init):
                if isinstance(node, ast.Call) and ast.unparse(node.func) == "self._comm.allgather":
                    assert ast.unparse(node.args[0].elts[-1]) == "self.reverse_compiler_options"
                    node.args[0].elts.pop()
                if isinstance(node, ast.Constant) and node.value == "MPI ranks must agree on objective interfaces and reverse compiler options":
                    node.value = "MPI ranks must agree on objective interfaces"
            index = next(i for i, node in enumerate(init.body) if isinstance(node, ast.If) and ast.unparse(node.test) == "self.reverse_compiler_options is None")
            branch = init.body[index]
            assert ast.unparse(branch.body[0]) == "self._reverse = jax.jit(reverse)"
            assert ast.unparse(branch.orelse[0]) == "self._reverse = jax.jit(reverse, compiler_options=self.reverse_compiler_options)"
            init.body[index:index + 1] = branch.body
            removed = 0
            for node in ast.walk(cls):
                if isinstance(node, ast.Call):
                    for keyword in list(node.keywords):
                        if keyword.arg == "reverse_compiler_options":
                            assert ast.unparse(keyword.value) == "self.reverse_compiler_options"
                            node.keywords.remove(keyword)
                            removed += 1
            assert removed == 1
        elif name.endswith("finite_response.py"):
            helper = next(node for node in restored.body if isinstance(node, ast.FunctionDef) and node.name == "checkpoint_compilation_options")
            expected = ast.parse('def checkpoint_compilation_options(config):\n    level = config.get("reverse_backend_optimization_level")\n    return {} if level is None else {"reverse_compiler_options": {"xla_backend_optimization_level": level}}').body[0]
            assert ast.dump(helper) == ast.dump(expected)
            restored.body.remove(helper)
            removed = 0
            for node in ast.walk(restored):
                if isinstance(node, ast.Call) and ast.unparse(node.func) == "CheckpointedIntegrator":
                    for keyword in list(node.keywords):
                        if keyword.arg is None and ast.unparse(keyword.value) == "checkpoint_compilation_options(response.config)":
                            node.keywords.remove(keyword)
                            removed += 1
            assert removed == 2
        else:
            main = next(node for node in restored.body if isinstance(node, ast.FunctionDef) and node.name == "main")
            scope_guards = 0
            for container in ast.walk(main):
                if not hasattr(container, "body") or not isinstance(container.body, list):
                    continue
                for candidate in list(container.body):
                    if isinstance(candidate, ast.If) and isinstance(candidate.test, ast.BoolOp) and ast.unparse(candidate.test.values[0]) == "args.reverse_backend_optimization_level is not None":
                        assert len(candidate.body) == 1 and ast.unparse(candidate.body[0]) == "parser.error('reverse backend optimization options require finite-response matrix cases')"
                        container.body.remove(candidate)
                        scope_guards += 1
            assert scope_guards == 2
            removed = []
            for node in list(main.body):
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and node.value.args and isinstance(node.value.args[0], ast.Constant) and node.value.args[0].value == "--reverse-backend-optimization-level":
                    main.body.remove(node)
                    removed.append("parser")
                if isinstance(node, ast.If) and ast.unparse(node.test) == "args.reverse_backend_optimization_level is not None":
                    assert ast.unparse(node.body[0]) == "config['reverse_backend_optimization_level'] = args.reverse_backend_optimization_level"
                    main.body.remove(node)
                    removed.append("configuration")
            assert removed == ["parser", "configuration"]
        assert without_docs(before) == without_docs(restored), name
        changes.append(dict(path=name, before_sha256=hashlib.sha256(raw).hexdigest(), after_sha256=ref(name)["sha256"],
                            default_execution_ast_restored_exactly=True))
    name = "benchmarks/ad_demos/native_reverse_regression.py"
    raw = archive.read(name)
    assert hashlib.sha256(raw).hexdigest() == parent["provenance"]["source_sha256"][name]
    before = next(node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef) and node.name == "run")
    after = next(node for node in ast.parse(Path(name).read_text()).body if isinstance(node, ast.FunctionDef) and node.name == "run")
    assert [ast.dump(node) for node in before.body if isinstance(node, ast.For)] == [ast.dump(node) for node in after.body if isinstance(node, ast.For)]
    changes.append(dict(path=name, before_sha256=hashlib.sha256(raw).hexdigest(), after_sha256=ref(name)["sha256"],
                        independent_oracle_and_derivative_checks_ast_unchanged=True,
                        change="The regression driver selects the new public compilation option and records it."))
changed_set = {row["path"] for row in changes}
for name, digest in parent["provenance"]["source_sha256"].items():
    if name not in changed_set and not name.endswith("/triage.py"):
        assert ref(name)["sha256"] == digest, name
result = dict(status="passed", producer=ref(__file__), parent=ref(parent_path), source_archive=ref(archive_path),
              changes=changes, checkpoint_store_ast_unchanged=True, physical_kernel_sources_unchanged=True,
              scope="The new optional API applies compiler options only to the existing reverse function. Reversing the enumerated API/metadata additions restores the complete default execution AST exactly. The native regression retains its independent oracle and derivative checks. This source compatibility proof is separate from runtime regression acceptance.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status=result["status"], changed_sources=len(changes))))
