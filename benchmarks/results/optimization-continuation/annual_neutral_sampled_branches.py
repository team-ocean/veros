"""Survey neutral abs/max active sets on three archived annual input frames."""

import ast
import copy
import hashlib
import json
from pathlib import Path
import time
import types

import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "annual-neutral-sampled-branches-specification.json"
SPEC = json.loads(SPEC_PATH.read_text())
DIRECTORY = ROOT / "annual-neutral-sampled-branches-cpu"
DIRECTORY.mkdir(exist_ok=False)
STARTED = time.perf_counter()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


local = json.loads(checked(SPEC["localization"]).read_text())
parent = json.loads(checked(local["parent"]).read_text())
assert local["status"] == "measured"
for name in ("veros/core/density/gsw.py", "veros/core/isoneutral/isoneutral.py"):
    assert ref(name)["sha256"] == local["provenance"]["source_sha256"][name]
    assert ref(name)["sha256"] == parent["provenance"]["source_sha256"][name]

gsw_source = Path("veros/core/density/gsw.py")
gsw_tree = ast.parse(gsw_source.read_text())
gsw_tree.body = [node for node in gsw_tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
for node in gsw_tree.body:
    if isinstance(node, ast.FunctionDef):
        node.decorator_list = []
gsw_namespace = dict(npx=np, safe_sqrt=np.sqrt, runtime_settings=types.SimpleNamespace(pyom_compatibility_mode=False))
exec(compile(ast.fix_missing_locations(gsw_tree), "<source-gsw-numpy>", "exec"), gsw_namespace)

neutral_source = Path("veros/core/isoneutral/isoneutral.py")
source_tree = ast.parse(neutral_source.read_text())
original = next(node for node in source_tree.body if isinstance(node, ast.FunctionDef)
                and node.name == "isoneutral_diffusion_pre")
required_variables = sorted({node.attr for node in ast.walk(original) if isinstance(node, ast.Attribute)
                            and isinstance(node.value, ast.Name) and node.value.id == "vs"})
helpers = [copy.deepcopy(node) for node in source_tree.body if isinstance(node, ast.FunctionDef)
           and node.name in ("dm_taper", "neutral_slope")]
for node in helpers:
    node.decorator_list = []
candidate = copy.deepcopy(original)
candidate.decorator_list = []


class Instrument(ast.NodeTransformer):
    def __init__(self):
        self.replacements = 0

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "neutral_slope":
            horizontal = node.args[0].id
            mask = {"drodxe": "vs.maskU[1:-2, 2:-2, ki:]", "drodyn": "vs.maskV[2:-2, 1:-2, ki:]",
                    "drodxb": "vs.maskW[2:-2, 2:-2, :-1]", "drodyb": "vs.maskW[2:-2, 2:-2, :-1]"}[horizontal]
            node.func.id = "capture_slope"
            node.keywords.append(ast.keyword(arg="wet", value=ast.parse(mask, mode="eval").body))
            self.replacements += 1
        elif (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
              and node.func.value.id == "npx" and node.func.attr == "maximum"):
            assert ast.unparse(node.args[0]) == "settings.K_iso_steep"
            axis = "U" if self.replacements == 1 else "V"
            mask = "vs.maskU[1:-2, 2:-2, ki:]" if axis == "U" else "vs.maskV[2:-2, 1:-2, ki:]"
            node.func = ast.Name(id="capture_maximum", ctx=ast.Load())
            node.keywords.append(ast.keyword(arg="wet", value=ast.parse(mask, mode="eval").body))
            self.replacements += 1
        return self.generic_visit(node)


instrument = Instrument()
candidate = instrument.visit(candidate)
assert instrument.replacements == 6


class Restore(ast.NodeTransformer):
    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id in ("capture_slope", "capture_maximum"):
            if node.func.id == "capture_slope":
                node.func.id = "neutral_slope"
            else:
                node.func = ast.Attribute(value=ast.Name(id="npx", ctx=ast.Load()), attr="maximum", ctx=ast.Load())
            node.keywords = [keyword for keyword in node.keywords if keyword.arg != "wet"]
        return self.generic_visit(node)


restored = Restore().visit(copy.deepcopy(candidate))
restored.decorator_list = copy.deepcopy(original.decorator_list)
assert ast.dump(restored) == ast.dump(original)
observer_path = DIRECTORY / "source_neutral_branch_observer.py"
observer_tree = ast.fix_missing_locations(ast.Module(body=helpers + [candidate], type_ignores=[]))
observer_path.write_text(ast.unparse(observer_tree) + "\n")


def update(array, index, value):
    out = array.copy()
    out[index] = value
    return out


def add(array, index, value):
    out = array.copy()
    out[index] += value
    return out


def evaluate(archive, label):
    settings = dict(parent["settings"])
    settings.update({name[len(label + "_parameter_"):]: archive[name].item()
                     for name in archive.files if name.startswith(label + "_parameter_")})
    assert settings["eq_of_state_type"] == 5 and not settings["enable_partial_cells"]
    assert settings["enable_neutral_nonstable_zero_slope"]
    absent = {name for name in required_variables if label + "_" + name not in archive.files}
    assert absent <= {"hfacU", "hfacV"}
    # These attributes occur only in the inactive partial-cell branches and
    # were never allocated in this recorded nonpartial configuration.
    variables = {name: archive[label + "_" + name] for name in required_variables if name not in absent}
    shape = variables["temp"].shape[:3]
    dimensions = dict(xt=shape[0], xu=shape[0], yt=shape[1], yu=shape[1], zt=shape[2], zw=shape[2])
    state = types.SimpleNamespace(variables=types.SimpleNamespace(**variables), settings=types.SimpleNamespace(**settings),
                                  dimensions=dimensions)
    pairs, maxima = [], []
    density = types.SimpleNamespace(
        get_drhodT=lambda state, s, t, p: gsw_namespace["gsw_drhodT"](s, t, p),
        get_drhodS=lambda state, s, t, p: gsw_namespace["gsw_drhodS"](s, t, p))
    namespace = dict(npx=np, stable_divide=np.divide, update=update, update_add=add, at=np.index_exp,
                     density=density, KernelOutput=lambda **kwargs: kwargs,
                     allocate=lambda dimensions, axes: np.zeros(tuple(dimensions[axis] for axis in axes)))
    exec(compile(ast.fix_missing_locations(ast.Module(body=copy.deepcopy(helpers), type_ignores=[])),
                 "<source-neutral-helpers-numpy>", "exec"), namespace)

    def capture_slope(horizontal, vertical, zero_nonstable=False, wet=None):
        slope = namespace["neutral_slope"](horizontal, vertical, zero_nonstable=zero_nonstable)
        pairs.append((horizontal, vertical, slope, np.asarray(wet, dtype=bool)))
        return slope

    def capture_maximum(floor, tapered, wet=None):
        maxima.append((tapered - floor, np.asarray(wet, dtype=bool)))
        return np.maximum(floor, tapered)

    namespace.update(capture_slope=capture_slope, capture_maximum=capture_maximum)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(candidate)], type_ignores=[])),
                 "<source-neutral-kernel-numpy>", "exec"), namespace)
    coefficients = namespace["isoneutral_diffusion_pre"](state)
    assert len(pairs) == 16 and len(maxima) == 8
    assert all(np.isfinite(value).all() for value in coefficients.values())
    return pairs, maxima, coefficients, settings


def concatenate(pairs, kind):
    index = dict(horizontal=0, vertical=1, slope=2, wet=3)[kind]
    return np.concatenate([row[index].ravel() for row in pairs])


def pack(name, masks, payload):
    payload[name] = np.packbits(masks)


frames = []
for frame in local["snapshots"]:
    assert frame["input_step"] in (1, 14, 250)
    arrays = checked(frame["arrays"])
    payload = {}
    comparisons = []
    baseline = None
    with np.load(arrays, allow_pickle=False) as archive:
        for label in ("baseline", "plus", "minus"):
            pairs, maxima, coefficients, settings = evaluate(archive, label)
            slope_shapes = [row[0].shape for row in pairs]
            maximum_shapes = [row[0].shape for row in maxima]
            h, v, slope, wet = (concatenate(pairs, kind) for kind in ("horizontal", "vertical", "slope", "wet"))
            margin = np.concatenate([row[0].ravel() for row in maxima])
            maximum_wet = np.concatenate([row[1].ravel() for row in maxima])
            masks = dict(horizontal_positive=h > 0, horizontal_negative=h < 0, horizontal_zero=h == 0,
                         stable=v < 0, slope_positive=slope > 0, slope_negative=slope < 0, wet=wet,
                         maximum_tapered_arm=margin > 0, maximum_floor_arm=margin < 0,
                         maximum_tie=margin == 0, maximum_wet=maximum_wet)
            for name, mask in masks.items():
                pack(label + "_" + name, mask, payload)
            if baseline is None:
                baseline = dict(h=h.copy(), v=v.copy(), slope=slope.copy(), wet=wet.copy(),
                                margin=margin.copy(), maximum_wet=maximum_wet.copy(),
                                coefficients={name: value.copy() for name, value in coefficients.items()})
            active = wet & baseline["wet"] & (v < 0) & (baseline["v"] < 0)
            horizontal_change = (np.sign(h) != np.sign(baseline["h"])) & active
            raw_sign_change = (np.sign(h) != np.sign(baseline["h"])) & wet & baseline["wet"]
            maximum_active = maximum_wet & baseline["maximum_wet"]
            maximum_change = (np.sign(margin) != np.sign(baseline["margin"])) & maximum_active
            coefficient_changes = {name: float(np.max(abs(value - baseline["coefficients"][name])))
                                   for name, value in coefficients.items()}
            comparison = dict(label=label, wet_stable_horizontal_sign_changes=int(horizontal_change.sum()),
                all_wet_horizontal_sign_changes=int(raw_sign_change.sum()),
                wet_stable_sign_change_maximum_abs_gradient=float(np.max(abs(h[horizontal_change]))) if horizontal_change.any() else 0.,
                wet_stable_sign_change_maximum_abs_slope=float(np.max(abs(slope[horizontal_change]))) if horizontal_change.any() else 0.,
                wet_stable_sign_change_minimum_abs_vertical=float(np.min(abs(v[horizontal_change]))) if horizontal_change.any() else None,
                wet_maximum_arm_changes=int(maximum_change.sum()),
                wet_maximum_floor_count=int(np.sum((margin < 0) & maximum_wet)),
                wet_maximum_tapered_count=int(np.sum((margin > 0) & maximum_wet)),
                wet_maximum_tie_count=int(np.sum((margin == 0) & maximum_wet)),
                wet_maximum_margin_range=[float(np.min(margin[maximum_wet])), float(np.max(margin[maximum_wet]))],
                K_iso_steep=float(settings["K_iso_steep"]), K_iso_0=float(settings["K_iso_0"]),
                maximum_absolute_coefficient_changes=coefficient_changes,
                stable_predicate_changes=int(np.sum(((v < 0) != (baseline["v"] < 0)) & wet)),
                source_reconstruction_native_identity_claimed=False)
            comparisons.append(comparison)
            del pairs, maxima, coefficients, h, v, slope, wet, margin, maximum_wet, masks
    payload["slope_shapes"] = np.asarray(slope_shapes)
    payload["maximum_shapes"] = np.asarray(maximum_shapes)
    # The shapes/count metadata binds every packed mask to a source-call order.
    payload["slope_count"] = np.asarray(baseline["h"].size)
    payload["maximum_count"] = np.asarray(baseline["margin"].size)
    output = DIRECTORY / f"day-{frame['input_step']}-branches.npz"
    np.savez_compressed(output, **payload)
    frames.append(dict(input_step=frame["input_step"], input_arrays=frame["arrays"], arrays=ref(output), comparisons=comparisons))
    del baseline, payload

result = dict(status="measured", producer=ref(__file__), specification=ref(SPEC_PATH), localization=SPEC["localization"],
    sources=[ref(gsw_source), ref(neutral_source), ref(observer_path)], restored_numerical_AST_identical=True,
    required_input_variables=required_variables, frames=frames, source_neutral_evaluations=9,
    model_steps=0, AD_calls=0, seconds=time.perf_counter() - STARTED,
    original_annual_failure_preserved=True, annual_admission_promoted=False,
    decision="Survey only three complete archived baseline and actual perturbed input frames. Horizontal sign and maximum-arm changes remain sampled active-set evidence; unchanged masks cannot exclude unobserved annual switching. NumPy source reconstruction is not identity with a compiled native intermediate or a resolved annual error bound.")
(DIRECTORY / "result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status=result["status"], seconds=result["seconds"], frames=len(frames))), flush=True)
