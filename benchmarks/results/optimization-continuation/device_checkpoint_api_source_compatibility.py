"""Verify device placement adds no changes to default checkpoint arithmetic."""

from pathlib import Path
import ast
import copy
import hashlib
import json
import zipfile

root = Path(__file__).resolve().parent
output = root / "device-checkpoint-api-source-compatibility.json"
assert not output.exists()
baseline_path = root / "device-checkpoint-api-before.json"
baseline = json.loads(baseline_path.read_text())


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


def remove_optional_argument(function, name):
    index = next(i for i, argument in enumerate(function.args.kwonlyargs) if argument.arg == name)
    assert isinstance(function.args.kw_defaults[index], ast.Constant) and function.args.kw_defaults[index].value is None
    function.args.kwonlyargs.pop(index)
    function.args.kw_defaults.pop(index)


assert ref(baseline["archive"]["path"])["sha256"] == baseline["archive"]["sha256"]
assert ref(baseline["parent_acceptance"]["path"])["sha256"] == baseline["parent_acceptance"]["sha256"]
changes = []
with zipfile.ZipFile(baseline["archive"]["path"]) as archive:
    for name in ("veros/checkpointing.py", "benchmarks/ad_demos/finite_response.py", "benchmarks/ad_demos/__main__.py"):
        raw = archive.read(name)
        assert hashlib.sha256(raw).hexdigest() == baseline["sources"][name]
        before, after = ast.parse(raw), ast.parse(Path(name).read_text())
        restored = copy.deepcopy(after)
        if name == "veros/checkpointing.py":
            store = next(node for node in restored.body if isinstance(node, ast.ClassDef) and node.name == "CheckpointStore")
            init = next(node for node in store.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
            remove_optional_argument(init, "ram_device")
            init.body = [node for node in init.body if not (isinstance(node, ast.Assign) and any(ast.unparse(target) == "self.ram_device" for target in node.targets))]
            removed = 0
            for node in ast.walk(init):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
                    for keyword in list(node.keywords):
                        if keyword.arg in ("ram_storage_device", "ram_storage_platform"):
                            node.keywords.remove(keyword)
                            removed += 1
            assert removed == 2
            save = next(node for node in store.body if isinstance(node, ast.FunctionDef) and node.name == "save")
            replaced = 0
            for node in ast.walk(save):
                if not hasattr(node, "body") or not isinstance(node.body, list):
                    continue
                for index, candidate in enumerate(node.body):
                    if isinstance(candidate, ast.If) and ast.unparse(candidate.test) == "self.ram_device is None":
                        assert ast.unparse(candidate.body[0]) == "data = [np.array(leaf, copy=True) for leaf in jax.device_get(leaves)]"
                        assert ast.unparse(candidate.orelse[0]) == "data = [jax.device_put(leaf, device=self.ram_device, may_alias=False) for leaf in leaves]"
                        node.body[index:index + 1] = candidate.body
                        replaced += 1
            assert replaced == 1
            driver = next(node for node in restored.body if isinstance(node, ast.ClassDef) and node.name == "CheckpointedIntegrator")
            method = next(node for node in driver.body if isinstance(node, ast.FunctionDef) and node.name == "value_and_grad")
            remove_optional_argument(method, "checkpoint_device")
            assignments = [node for node in method.body if isinstance(node, ast.Assign) and any(ast.unparse(target) == "store_options" for target in node.targets)]
            assert len(assignments) == 1
            assert ast.unparse(assignments[0].value) == "{} if checkpoint_device is None else {'ram_device': checkpoint_device}"
            method.body.remove(assignments[0])
            removed_options, removed_signature = 0, 0
            for node in ast.walk(method):
                if isinstance(node, ast.Call) and ast.unparse(node.func) == "CheckpointStore":
                    for keyword in list(node.keywords):
                        if keyword.arg is None and ast.unparse(keyword.value) == "store_options":
                            node.keywords.remove(keyword)
                            removed_options += 1
                if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "signature" for target in node.targets):
                    for element in list(node.value.elts):
                        if ast.unparse(element) == "None if checkpoint_device is None else checkpoint_device.platform":
                            node.value.elts.remove(element)
                            removed_signature += 1
            assert removed_options == removed_signature == 1
        elif name.endswith("finite_response.py"):
            helper = next(node for node in restored.body if isinstance(node, ast.FunctionDef) and node.name == "checkpoint_storage_options")
            expected = ast.parse('def checkpoint_storage_options(config):\n    if config.get("checkpoint_storage", "host") != "device":\n        return {}\n    import jax\n    return {"checkpoint_device": jax.devices(config.get("device", "cpu"))[0]}').body[0]
            assert ast.dump(helper) == ast.dump(expected)
            restored.body.remove(helper)
            removed = 0
            for node in ast.walk(restored):
                if isinstance(node, ast.Call):
                    for keyword in list(node.keywords):
                        if keyword.arg is None and ast.unparse(keyword.value) == "checkpoint_storage_options(self.response.config)":
                            node.keywords.remove(keyword)
                            removed += 1
            assert removed == 2
        else:
            main = next(node for node in restored.body if isinstance(node, ast.FunctionDef) and node.name == "main")
            removed = []
            for node in list(main.body):
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and node.value.args and isinstance(node.value.args[0], ast.Constant) and node.value.args[0].value == "--checkpoint-storage":
                    main.body.remove(node)
                    removed.append("parser")
                if isinstance(node, ast.If) and ast.unparse(node.test) == "args.checkpoint_storage is not None":
                    assert ast.unparse(node.body[0]) == "config['checkpoint_storage'] = args.checkpoint_storage"
                    main.body.remove(node)
                    removed.append("configuration")
            assert removed == ["parser", "configuration"]
            guards, platform_changes = 0, 0
            for node in ast.walk(main):
                if isinstance(node, ast.If) and isinstance(node.test, ast.BoolOp) and isinstance(node.test.values[0], ast.BoolOp):
                    first = node.test.values[0]
                    if ast.unparse(first) == "args.reverse_backend_optimization_level is not None or args.checkpoint_storage is not None":
                        node.test.values[0] = first.values[0]
                        guards += 1
                if isinstance(node, ast.Constant) and node.value == "checkpoint execution options require finite-response matrix cases":
                    node.value = "reverse backend optimization options require finite-response matrix cases"
                if isinstance(node, ast.Assign) and any(ast.unparse(target) == "environment['JAX_PLATFORMS']" for target in node.targets):
                    assert isinstance(node.value, ast.IfExp) and node.value.orelse.value == "cuda,cpu"
                    node.value.orelse.value = "cuda"
                    platform_changes += 1
            assert guards == 2 and platform_changes == 1
        assert without_docs(before) == without_docs(restored), name
        changes.append(dict(path=name, before_sha256=hashlib.sha256(raw).hexdigest(), after_sha256=ref(name)["sha256"],
                            default_checkpoint_arithmetic_ast_restored_exactly=True))
    name = "benchmarks/ad_demos/native_reverse_regression.py"
    before = next(node for node in ast.parse(archive.read(name)).body if isinstance(node, ast.FunctionDef) and node.name == "run")
    after = next(node for node in ast.parse(Path(name).read_text()).body if isinstance(node, ast.FunctionDef) and node.name == "run")
    assert [ast.dump(node) for node in before.body if isinstance(node, ast.For)] == [ast.dump(node) for node in after.body if isinstance(node, ast.For)]
    changes.append(dict(path=name, before_sha256=baseline["sources"][name], after_sha256=ref(name)["sha256"],
                        independent_oracle_and_derivative_checks_ast_unchanged=True,
                        validation_extension="Use public value_and_grad with one step, the same terminal cotangent, and selectable checkpoint storage."))
result = dict(status="passed", producer=ref(__file__), baseline=ref(baseline_path), changes=changes,
              device_copy_matches_validated_prototype=True, default_ram_location_changed=False,
              default_compilation_policy_changed=False, gpu_launcher_includes_cpu_backend_for_callbacks=True,
              scope="Default checkpoint arithmetic is restored exactly after removing the enumerated placement API and metadata additions. The device branch uses the same nonaliasing copy as the validated prototype. GPU workers now retain the CPU backend required by solver callbacks. Native runtime acceptance remains a separate gate.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status=result["status"], changed_sources=len(changes))))
