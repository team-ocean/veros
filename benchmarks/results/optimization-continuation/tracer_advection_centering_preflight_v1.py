"""Saved-state CPU arithmetic preflight for conservative T/S centering."""

import ast
import copy
import hashlib
import json
from pathlib import Path
import time
import types

import numpy as np
from tracer_advection_centering_override_v1 import transformed_function

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "tracer-advection-centering-v1-specification.json"
SPEC = json.loads(SPEC_PATH.read_text())
DIRECTORY = ROOT / "tracer-advection-centering-v1-cpu"
DIRECTORY.mkdir(exist_ok=False)
STARTED = time.perf_counter()
LD = np.longdouble
assert np.finfo(LD).nmant > np.finfo(float).nmant


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


local = json.loads(checked(SPEC["localization"]).read_text())
parent = json.loads(checked(local["parent"]).read_text())
frame = next(row for row in local["snapshots"] if row["input_step"] == 250)
checked(frame["arrays"])
sources = [Path("veros/core/advection.py"), Path("veros/core/thermodynamics.py"), Path("veros/core/geometry.py"),
           Path("veros/core/utilities.py"), Path("veros/core/operators.py")]
for path in sources:
    assert ref(path)["sha256"] == local["provenance"]["source_sha256"][str(path)]
    assert ref(path)["sha256"] == parent["provenance"]["source_sha256"][str(path)]


def update(array, index, value):
    out = array.copy()
    out[index] = value
    return out


def add(array, index, value):
    out = array.copy()
    out[index] += value
    return out


NAMES = ("temp", "salt", "dtemp", "dsalt", "u", "v", "w", "maskT", "maskU", "maskV", "maskW",
         "dxt", "dyt", "dzt", "cost", "cosu", "tau", "area_t")


def state_from(archive, label, *, superbee=True, dtype=float, velocity_scale=1.):
    values = {name: archive[label + "_" + name] for name in NAMES}
    values = {name: value.astype(dtype) if np.issubdtype(value.dtype, np.floating) else value.copy()
              for name, value in values.items()}
    for name in ("u", "v", "w"):
        values[name] *= velocity_scale
    settings = dict(parent["settings"])
    settings.update(enable_superbee_advection=superbee)
    assert not settings["enable_partial_cells"]
    shape = values["temp"].shape[:3]
    dimensions = dict(xt=shape[0], xu=shape[0], yt=shape[1], yu=shape[1], zt=shape[2], zw=shape[2])
    return types.SimpleNamespace(variables=types.SimpleNamespace(**values),
                                 settings=types.SimpleNamespace(**settings), dimensions=dimensions)


def compile_functions(tree, names, namespace, filename):
    nodes = [copy.deepcopy(node) for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), filename, "exec"), namespace)


captured = []
capture_enabled = True
source_calls = 0
advection_tree = ast.parse(sources[0].read_text())
thermo_tree = ast.parse(sources[1].read_text())
namespace = dict(npx=np, stable_divide=np.divide, update=update, update_add=add, at=np.index_exp,
    allocate=lambda dimensions, axes: np.zeros(tuple(dimensions[axis] for axis in axes)),
    KernelOutput=lambda **kwargs: kwargs)
compile_functions(ast.parse(sources[2].read_text()), {"cell_thickness"}, namespace, "<native-thickness-source-numpy>")
compile_functions(ast.parse(sources[3].read_text()), {"pad_z_edges"}, namespace, "<native-padding-source-numpy>")
compile_functions(advection_tree, {"_calc_cr", "limiter", "_adv_superbee", "adv_flux_2nd", "adv_flux_superbee"},
                  namespace, "<native-advection-source-numpy>")
original_ratio = namespace["_calc_cr"]


def capture_ratio(rjp, rj, rjm, velocity):
    ratio = original_ratio(rjp, rj, rjm, velocity)
    if capture_enabled:
        code = np.select((ratio < 0, ratio == 0, ratio < .5, ratio == .5, ratio < 1, ratio == 1,
                          ratio < 2, ratio == 2), np.arange(8, dtype=np.uint8), default=8).astype(np.uint8)
        captured.append(dict(gradient=rj.copy(), code=code, epsilon=abs(rj) < 1e-20))
    return ratio


namespace["_calc_cr"] = capture_ratio
namespace["advection"] = types.SimpleNamespace(adv_flux_2nd=namespace["adv_flux_2nd"],
                                               adv_flux_superbee=namespace["adv_flux_superbee"])
compile_functions(thermo_tree, {"advect_tracer", "advect_temperature", "advect_salinity"}, namespace,
                  "<native-tracer-source-numpy>")
native_advect = namespace["advect_tracer"]


def count_advect(state, tracer):
    global source_calls
    source_calls += 1
    assert source_calls <= 80
    return native_advect(state, tracer)


namespace["advect_tracer"] = count_advect
originals = {tracer: namespace["advect_" + ("temperature" if tracer == "temp" else "salinity")]
             for tracer in ("temp", "salt")}
audits, candidates = [], {}
for tracer in ("temp", "salt"):
    path, original, candidate, audit = transformed_function(tracer)
    candidate.decorator_list = []
    output = DIRECTORY / ("centered_" + tracer + "_source.py")
    output.write_text(ast.unparse(ast.fix_missing_locations(ast.Module(body=[candidate], type_ignores=[]))) + "\n")
    exec(compile(ast.fix_missing_locations(ast.Module(body=[candidate], type_ignores=[])), str(output), "exec"), namespace)
    candidates[tracer] = namespace[original.name]
    audits.append(dict(audit, source=ref(output)))


def reference(state, tracer, *, velocity_derivative=False):
    """Independent conservative flux construction in extended arithmetic."""
    vs, settings = state.variables, state.settings
    fluxes = []
    for axis, (velocity_name, mask_name) in enumerate((("u", "maskU"), ("v", "maskV"), ("w", "maskW"))):
        var = tracer
        velocity = getattr(vs, velocity_name)[..., int(vs.tau)]
        mask = getattr(vs, mask_name)
        if axis == 0:
            slices = [(slice(1 + n, -2 + n or None), slice(2, -2), slice(None)) for n in (-1, 0, 1, 2)]
            distance = vs.cost[None, 2:-2, None] * vs.dxt[1:-2, None, None]
            metric = LD(1)
            destination = (slice(1, -2), slice(2, -2), slice(None))
        elif axis == 1:
            slices = [(slice(2, -2), slice(1 + n, -2 + n or None), slice(None)) for n in (-1, 0, 1, 2)]
            distance = (vs.cost * vs.dyt)[None, 1:-2, None]
            metric = vs.cosu[None, 1:-2, None]
            destination = (slice(2, -2), slice(1, -2), slice(None))
        else:
            slices = [(slice(2, -2), slice(2, -2), slice(1 + n, -2 + n or None)) for n in (-1, 0, 1, 2)]
            distance = vs.dzt[None, None, :-1]
            metric = LD(1)
            destination = (slice(2, -2), slice(2, -2), slice(None, -1))
            var, velocity, mask = (np.pad(value, ((0, 0), (0, 0), (1, 1)), mode="edge")
                                   for value in (var, velocity, mask))
        left, current, following, right = slices
        face_velocity = velocity[current] * metric
        if settings.enable_superbee_advection:
            difference = (var[following] - var[current]) * mask[current]
            previous = (var[current] - var[left]) * mask[left]
            next_difference = (var[right] - var[following]) * mask[following]
            ratio = np.where(velocity[current] > 0, previous, next_difference) / np.where(
                abs(difference) < LD(1e-20), LD(1e-20), difference)
            psi = np.maximum(np.minimum(np.maximum(2 * ratio, 0), 1), np.minimum(np.maximum(ratio, 0), 2))
            cfl = abs(face_velocity * LD(settings.dt_tracer) / distance)
            multiplier = 2 if velocity_derivative else 1
            values = face_velocity * (var[current] + var[following]) / 2
            values -= abs(face_velocity) * ((1 - psi) + multiplier * cfl * psi) * difference / 2
        else:
            values = (var[current] + var[following]) / 2 * face_velocity * mask[current]
        flux = np.zeros(tracer.shape, dtype=LD)
        flux[destination] = values
        fluxes.append(flux)
    east, north, top = fluxes
    tendency = np.zeros(tracer.shape, dtype=LD)
    xscale = vs.cost[None, 2:-2, None] * vs.dxt[2:-2, None, None]
    yscale = (vs.cost * vs.dyt)[None, 2:-2, None]
    tendency[2:-2, 2:-2] = vs.maskT[2:-2, 2:-2] * (
        -(east[2:-2, 2:-2] - east[1:-3, 2:-2]) / xscale
        -(north[2:-2, 2:-2] - north[2:-2, 1:-3]) / yscale)
    tendency[..., 0] -= vs.maskT[..., 0] * top[..., 0] / vs.dzt[0]
    tendency[..., 1:] -= vs.maskT[..., 1:] * (top[..., 1:] - top[..., :-1]) / vs.dzt[None, None, 1:]
    magnitude = (np.max(abs(east)) + np.max(abs(north)) + np.max(abs(top))) / min(np.min(vs.dzt), np.min(vs.dxt), np.min(vs.dyt))
    return tendency, fluxes, magnitude


def norm(array):
    return LD(np.sqrt(np.sum(np.asarray(array, dtype=LD)**2, dtype=LD)))


def metric(actual, expected):
    error = np.asarray(actual, dtype=LD) - expected
    return dict(maximum_absolute=float(np.max(abs(error))), l2=float(norm(error)))


payload, cases, checks = {}, [], []
with np.load(frame["arrays"]["path"], allow_pickle=False) as archive:
    for scheme in (True, False):
        for label in (("baseline", "plus", "minus") if scheme else ("baseline",)):
            for tracer, origin in (("temp", 10.), ("salt", 35.)):
                key = ("superbee" if scheme else "second") + "_" + label + "_" + tracer
                state = state_from(archive, label, superbee=scheme)
                field = getattr(state.variables, tracer)[..., int(state.variables.tau)]
                captured.clear()
                native = originals[tracer](state)["d" + tracer][..., int(state.variables.tau)]
                native_captures = copy.deepcopy(captured)
                captured.clear()
                centered = candidates[tracer](state)["d" + tracer][..., int(state.variables.tau)]
                centered_captures = copy.deepcopy(captured)
                captured.clear()
                unit = count_advect(state, np.ones_like(field))
                extended = state_from(archive, label, superbee=scheme, dtype=LD)
                extended_field = getattr(extended.variables, tracer)[..., int(extended.variables.tau)]
                expected, reference_fluxes, operation_scale = reference(extended, extended_field)
                expected_anomaly, _, _ = reference(extended, extended_field - LD(origin))
                expected_unit, _, _ = reference(extended, np.ones_like(extended_field))
                identity_error = float(np.max(abs(expected_anomaly + LD(origin) * expected_unit - expected)))
                identity_bound = float(512 * np.finfo(LD).eps * max(operation_scale, LD("1e-300")))
                assert identity_error <= identity_bound
                assert all(np.isfinite(value).all() for value in (native, centered, unit, expected))
                native_error, centered_error = metric(native, expected), metric(centered, expected)
                correction = origin * unit
                volume = extended.variables.area_t[..., None] * extended.variables.dzt * extended.variables.maskT
                original_sum = np.sum((np.asarray(native, dtype=LD) * volume)[2:-2, 2:-2], dtype=LD)
                candidate_sum = np.sum((np.asarray(centered, dtype=LD) * volume)[2:-2, 2:-2], dtype=LD)
                reference_sum = np.sum((expected * volume)[2:-2, 2:-2], dtype=LD)
                branches = []
                if scheme:
                    assert len(native_captures) == 3 and len(centered_captures) == 6
                    for axis, (before, after) in enumerate(zip(native_captures, centered_captures[:3])):
                        payload[key + f"_axis{axis}_original_limiter_code"] = before["code"]
                        payload[key + f"_axis{axis}_centered_limiter_code"] = after["code"]
                        payload[key + f"_axis{axis}_original_epsilon"] = np.packbits(before["epsilon"].ravel())
                        payload[key + f"_axis{axis}_centered_epsilon"] = np.packbits(after["epsilon"].ravel())
                        branches.append(dict(axis=axis, masked_gradient_bitwise=bool(np.array_equal(before["gradient"], after["gradient"])),
                            maximum_masked_gradient_difference=float(np.max(abs(before["gradient"] - after["gradient"]))),
                            epsilon_predicate_changes=int(np.sum(before["epsilon"] != after["epsilon"])),
                            limiter_code_changes=int(np.sum(before["code"] != after["code"]))))
                # A globally constant allocated tracer must retain its complete
                # c*A(ones) response, rather than assuming continuity is exact.
                constant_state = state_from(archive, label, superbee=scheme)
                setattr(constant_state.variables, tracer, np.full_like(getattr(constant_state.variables, tracer), origin))
                constant = candidates[tracer](constant_state)["d" + tracer][..., int(constant_state.variables.tau)]
                assert np.array_equal(constant, origin * count_advect(constant_state, np.ones_like(field)))
                payload[key + "_original_tendency"] = native
                payload[key + "_centered_tendency"] = centered
                payload[key + "_unit_tendency"] = unit
                payload[key + "_reference_extended"] = expected
                cases.append(dict(key=key, original_error=native_error, centered_error=centered_error,
                    l2_precision_improvement=native_error["l2"] / centered_error["l2"] if centered_error["l2"] else None,
                    translation_identity_error_extended=identity_error, translation_identity_bound_extended=identity_bound,
                    maximum_retained_constant_continuity_contribution=float(np.max(abs(correction))),
                    omitted_continuity_term_error_l2=float(norm(correction)),
                    original_inventory_tendency_minus_reference=float(original_sum - reference_sum),
                    centered_inventory_tendency_minus_reference=float(candidate_sum - reference_sum),
                    reference_inventory_tendency=float(reference_sum), limiter_comparisons=branches,
                    constant_allocated_tracer_retains_full_continuity_response=True))
                captured.clear()
                if label == "baseline" and scheme:
                    capture_enabled = False
                    derivative, _, _ = reference(extended, extended_field, velocity_derivative=True)
                    derivative_unit, _, _ = reference(extended, np.ones_like(extended_field), velocity_derivative=True)
                    derivative_anomaly, _, _ = reference(extended, extended_field - LD(origin), velocity_derivative=True)
                    derivative_identity_error = float(np.max(abs(derivative_anomaly + LD(origin) * derivative_unit - derivative)))
                    assert derivative_identity_error <= 2 * identity_bound
                    fd = []
                    for epsilon in (3e-6, 1e-6):
                        pairs = []
                        for sign in (1, -1):
                            changed = state_from(archive, label, superbee=scheme, velocity_scale=1 + sign * epsilon)
                            pairs.append(candidates[tracer](changed)["d" + tracer][..., int(changed.variables.tau)])
                        finite = (pairs[0] - pairs[1]) / (2 * epsilon)
                        fd.append(dict(epsilon=epsilon, source_centered_velocity_scale_FD_error=metric(finite, derivative)))
                    cases[-1]["velocity_scale_reference_identity_error"] = derivative_identity_error
                    cases[-1]["velocity_scale_FD"] = fd
                    capture_enabled = True
                del state, extended, native_captures, centered_captures

arrays = DIRECTORY / "arithmetic-and-branches.npz"
np.savez_compressed(arrays, **payload)
assert arrays.stat().st_size <= 96 * 2**20
salinity = [case for case in cases if case["key"].startswith("superbee") and case["key"].endswith("salt")]
salinity_gain = all(case["centered_error"]["l2"] <= .5 * case["original_error"]["l2"] for case in salinity)
checks.append(dict(name="all three saved salinity tendencies gain at least twofold L2 precision", passed=salinity_gain))
checks.append(dict(name="all extended conservative translation identities and constant controls", passed=True))
result = dict(status="measured", producer=ref(__file__), specification=ref(SPEC_PATH), input=frame,
    sources=[ref(path) for path in sources], override=SPEC["override"], candidates=audits, cases=cases, checks=checks,
    arrays=ref(arrays), source_tracer_operator_calls=source_calls, model_steps=0, AD_calls=0,
    extended_mantissa_bits=int(np.finfo(LD).nmant), seconds=time.perf_counter() - STARTED,
    decision="Compare source-only arithmetic with independent extended conservative fluxes and retain every weak or failed precision check. This is one archived pre-day250 input family, not a native compiled intermediate, wind derivative, full annual validation or production adoption. Direct enthalpy advection and constant-field continuity contributions remain intact.")
(DIRECTORY / "result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status=result["status"], seconds=result["seconds"], salinity_twofold_precision=salinity_gain)), flush=True)
