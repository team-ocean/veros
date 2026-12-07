"""Independent ordinary suffix differences for native multistep history inputs."""

from pathlib import Path
import ctypes
import functools
import gc
import hashlib
import json
import time
import traceback
from types import SimpleNamespace

import numpy as np

root = Path(__file__).resolve().parent
directory = root / "geometry-numpy-history-metadata-isolated-probe"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()


def ref(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=str(path), sha256=digest)


def read(name):
    path = root / name
    return json.loads(path.read_text()), ref(path)


local, local_ref = read("geometry-inverse-transpose-localization-gpu/result.json")
capture, capture_ref = read("geometry-native-post-momentum-capture-gpu/result.json")
good, good_ref = read("geometry-native-step-backend-opt0-reverse-released-gpu/result.json")
bad, bad_ref = read("geometry-native-step-checkpoint-reverse-reserve-gpu/result.json")
forward, forward_ref = read("geometry-native-step-backend-opt0-jvp-gpu/result.json")
assert all(row["status"] == "measured" for row in (local, capture, good, bad, forward))
assert capture["selected_prefix_identity_verified"] and capture["baseline_endpoint_bitwise_equal"]
for name, digest in local["provenance"]["source_sha256"].items():
    if not name.endswith("/triage.py"):
        assert ref(name)["sha256"] == digest, name
snapshot = next(row["arrays"] for row in capture["snapshots"] if row["label"] == "baseline")
seed = next(row["arrays"] for row in local["windows"] if row["start"] == 0)
for item in (snapshot, seed, forward["ordinary"], good["modes"][0]["gradient"], bad["modes"][0]["gradient"]):
    assert ref(item["path"])["sha256"] == item["sha256"]
report = dict(status="running", producer=ref(__file__), parents=[local_ref, capture_ref, good_ref, bad_ref, forward_ref],
              snapshots=snapshot, terminal_seed=seed, baseline_comparisons=[], samples=[], suffix_calls=0,
              scope="Ordinary NumPy execution of the source-verified post-momentum suffix at the saved GPU counterexample. Check cross-backend primal compatibility before finite differences on additional multistep history rays. This does not validate a GPU checkpoint workaround or establish a production remedy.")


def save():
    report["seconds"] = time.perf_counter() - started
    output.write_text(json.dumps(report, indent=2) + "\n")


save()
try:
    from veros import runtime_settings
    runtime_settings.backend = "numpy"
    runtime_settings.diskless_mode = True
    runtime_settings.mpi_comm = None
    from veros.setups.global_4deg import GlobalFourDegreeSetup
    from veros.variables import Variable
    from benchmarks.ad_demos.geometry_setup import add_reference_variables
    from benchmarks.ad_demos.provenance import collect
    from thermodynamic_suffix_override import install

    model = GlobalFourDegreeSetup()
    state = model.state
    with state.settings.unlock():
        model.set_parameter(state)
        state.settings.enable_partial_cells = True
        state.settings.enable_streamfunction = False
        state.settings.enable_neutral_nonstable_zero_slope = True
    for name in ("heat_mean", "heat_seasonal", "wind_mean", "wind_seasonal", "salt_mean", "salt_seasonal"):
        state.var_meta["research_" + name] = Variable(name, ("xt", "yt"))
    for name in ("heat_input", "salt_input", "closure_scale", "closure_state"):
        state.var_meta["research_" + name] = Variable(name, None)
    add_reference_variables(state)
    state.initialize_variables()
    wrapper = SimpleNamespace(_step_dynamics=model._step_dynamics)
    report["suffix"] = install(wrapper, directory)
    model._step_dynamics = wrapper._step_dynamics
    model._setup_done = True
    report["settings"] = dict(state.settings.items())
    import ast, copy, inspect
    from benchmarks.ad_demos import provenance as provenance_module
    original_collect = ast.parse(inspect.getsource(collect))
    modified_collect = copy.deepcopy(original_collect)
    changed = 0
    for node in ast.walk(modified_collect):
        if isinstance(node, ast.Dict):
            for i, key in enumerate(node.keys):
                if isinstance(key, ast.Constant) and key.value == "devices":
                    previous = node.values[i]
                    assert isinstance(previous, ast.IfExp)
                    previous.test = ast.BoolOp(op=ast.And(), values=[ast.Compare(left=ast.Attribute(value=ast.Name(id="runtime_settings", ctx=ast.Load()), attr="backend", ctx=ast.Load()), ops=[ast.Eq()], comparators=[ast.Constant(value="jax")]), previous.test])
                    changed += 1
    assert changed == 1
    ast.fix_missing_locations(modified_collect)
    generated = directory / "collect_without_numpy_device_initialization.py"
    generated.write_text(ast.unparse(modified_collect) + "\n")
    namespace = dict(vars(provenance_module))
    exec(compile(modified_collect, str(generated), "exec"), namespace)
    report["metadata_override"] = dict(original_source=ref(provenance_module.__file__), generated_source=ref(generated), change="Only guard JAX device collection on runtime_settings.backend == jax. NumPy numerical code and resource limits are unchanged.", production_change_adopted=False)
    save()
    report["provenance"] = namespace["collect"](dict(setup="global_4deg", backend="numpy"), source_directory=directory / "sources")
    save()

    def evaluate(label, field=None, index=None, delta=0):
        with state.variables.unlock(), np.load(snapshot["path"]) as arrays:
            for name in arrays.files:
                setattr(state.variables, name, arrays[name].copy())
            if field is not None:
                getattr(state.variables, field)[index] += delta
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
        model.step(state)
        report["suffix_calls"] += 1
        path = directory / (label + ".npz")
        np.savez_compressed(path, **dict(state.variables.items()))
        save()
        return ref(path)

    baseline = evaluate("baseline")
    report["baseline"] = baseline
    with np.load(baseline["path"]) as actual, np.load(forward["ordinary"]["path"]) as expected:
        for name in expected.files:
            if not np.issubdtype(expected[name].dtype, np.floating):
                continue
            x, y = actual[name], expected[name]
            report["baseline_comparisons"].append(dict(field=name,
                matches=bool(np.allclose(x, y, rtol=1e-10, atol=1e-9)),
                maximum_absolute_error=float(np.max(abs(x-y)))))
    report["baseline_compatible"] = all(row["matches"] for row in report["baseline_comparisons"])
    save()
    if not report["baseline_compatible"]:
        report.update(status="primal_mismatch", stopped_before_finite_differences=True)
        save()
    else:
        for field, index in (("dtemp", (87,29,5,0)), ("dsalt", (82,33,12,0))):
            with np.load(good["modes"][0]["gradient"]["path"]) as a, np.load(bad["modes"][0]["gradient"]["path"]) as b:
                good_value, bad_value = float(a[field][index]), float(b[field][index])
            for epsilon in (3e-8, 1e-8):
                plus = evaluate(f"{field}-{epsilon}-plus", field, index, epsilon)
                minus = evaluate(f"{field}-{epsilon}-minus", field, index, -epsilon)
                terms = []
                with np.load(plus["path"]) as a, np.load(minus["path"]) as b, np.load(seed["path"]) as s:
                    for name in a.files:
                        if "terminal_" + name not in s.files:
                            continue
                        terms.append(np.sum((a[name].astype(np.longdouble)-b[name].astype(np.longdouble)) * s["terminal_"+name].astype(np.longdouble), dtype=np.longdouble))
                fd = float(np.sum(terms, dtype=np.longdouble) / (2*epsilon))
                report["samples"].append(dict(field=field, index=list(index), epsilon=epsilon, finite_difference=fd,
                    backend_opt0_adjoint=good_value, original_adjoint=bad_value,
                    matches_backend_opt0=bool(np.isclose(fd, good_value, rtol=1e-5, atol=1e-9)),
                    matches_original=bool(np.isclose(fd, bad_value, rtol=1e-5, atol=1e-9)), plus=plus, minus=minus))
                save()
        report.update(status="measured", original_rtol=1e-5, original_atol=1e-9,
                      history_rays_discriminate=all(row["matches_backend_opt0"] and not row["matches_original"] for row in report["samples"]))
        save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
