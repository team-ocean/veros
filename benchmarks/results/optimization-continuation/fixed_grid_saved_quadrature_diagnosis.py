"""Inspect saved native neutral and observation branches without trajectories."""

import ast
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
SPECIFICATION = ROOT / "fixed-grid-saved-quadrature-diagnosis-specification.json"
OUTPUT = ROOT / "fixed-grid-saved-quadrature-diagnosis.json"


def reference(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert reference(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def eos_derivatives(source):
    tree = ast.parse(checked(source).read_text())
    selected = [node for node in tree.body if isinstance(node, ast.Assign)]
    for name in ("gsw_drhodT", "gsw_drhodS"):
        node = copy.deepcopy(next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name))
        node.decorator_list = []
        selected.append(node)
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    namespace = dict(npx=np, safe_sqrt=np.sqrt)
    exec(compile(module, source["path"], "exec"), namespace)
    return namespace["gsw_drhodT"], namespace["gsw_drhodS"], hashlib.sha256(ast.dump(module).encode()).hexdigest()


def margins(horizontal, vertical, eligible, thresholds, maximum_examples):
    assert np.isfinite(horizontal[eligible]).all() and np.isfinite(vertical[eligible]).all()
    h, v = horizontal[eligible], vertical[eligible]
    tiny = np.maximum(abs(horizontal), abs(vertical))
    examples = []
    for flat in np.flatnonzero((eligible & (vertical == 0)).ravel())[:maximum_examples]:
        index = np.unravel_index(flat, vertical.shape)
        examples.append(dict(interior_index=[int(i) for i in index], horizontal=float(horizontal[index]),
                             vertical=float(vertical[index])))
    return dict(eligible_points=int(v.size), stable_points=int(np.count_nonzero(v < 0)),
                exactly_zero_vertical=int(np.count_nonzero(v == 0)),
                exactly_zero_both=int(np.count_nonzero((v == 0) & (h == 0))),
                minimum_absolute_vertical=float(np.min(abs(v))),
                minimum_joint_gradient=float(np.min(tiny[eligible])),
                near_zero=[dict(threshold=threshold, vertical=int(np.count_nonzero(abs(v) <= threshold)),
                                both=int(np.count_nonzero((abs(v) <= threshold) & (abs(h) <= threshold))))
                           for threshold in thresholds], zero_vertical_examples=examples)


def neutral_boundary(data, slot, derivatives, spec, compare_saved_coefficients):
    temperature, salinity = data["temp"][..., slot], data["salt"][..., slot]
    derivative_t = derivatives[0](salinity, temperature, abs(data["zt"])) * data["maskT"]
    derivative_s = derivatives[1](salinity, temperature, abs(data["zt"])) * data["maskT"]
    tz, sz, tx, sx, ty, sy = [np.zeros_like(temperature) for _ in range(6)]
    tz[..., :-1] = data["maskW"][..., :-1] * np.diff(temperature, axis=2) / data["dzw"][:-1]
    sz[..., :-1] = data["maskW"][..., :-1] * np.diff(salinity, axis=2) / data["dzw"][:-1]
    dx = data["dxu"][:-1, None, None] * data["cost"][None, :, None]
    tx[:-1] = data["maskU"][:-1] * np.diff(temperature, axis=0) / dx
    sx[:-1] = data["maskU"][:-1] * np.diff(salinity, axis=0) / dx
    ty[:, :-1] = data["maskV"][:, :-1] * np.diff(temperature, axis=1) / data["dyu"][None, :-1, None]
    sy[:, :-1] = data["maskV"][:, :-1] * np.diff(salinity, axis=1) / data["dyu"][None, :-1, None]
    sums = {"x": np.zeros((90, 40, 14)), "y": np.zeros((90, 40, 14))}
    lanes = []
    coefficient_checks = []
    wet = data["maskW"][2:-2, 2:-2, :-1].astype(bool)
    for kr in range(2):
        z = slice(kr, -1 + kr or None)
        drt, drs = derivative_t[2:-2, 2:-2, z], derivative_s[2:-2, 2:-2, z]
        vertical = drt * tz[2:-2, 2:-2, :-1] + drs * sz[2:-2, 2:-2, :-1]
        for direction in ("x", "y"):
            for neighbor in range(2):
                if direction == "x":
                    index = (slice(1 + neighbor, -3 + neighbor), slice(2, -2), z)
                    horizontal = drt * tx[index] + drs * sx[index]
                    fraction = data["hfacU"][index]
                    factor = data["dxu"][1 + neighbor:-3 + neighbor, None, None]
                else:
                    index = (slice(2, -2), slice(1 + neighbor, -3 + neighbor), z)
                    horizontal = drt * ty[index] + drs * sy[index]
                    fraction = data["hfacV"][index]
                    factor = (data["cosu"] * data["dyu"])[1 + neighbor:-3 + neighbor][None, :, None]
                eligible = wet & (fraction > 0)
                summary = margins(horizontal, vertical, eligible, spec["density_gradient_thresholds"],
                                  spec["maximum_examples"])
                stable = vertical < 0
                slope = -np.where(stable, horizontal, 0) / np.where(stable, np.minimum(0, vertical) - 1e-20, -1)
                taper = 0.5 * (1 + np.tanh((-abs(slope) + spec["iso_slopec"]) / spec["iso_dslope"]))
                sums[direction] += factor * data["K_iso"][2:-2, 2:-2, :-1] * taper * slope**2 * wet * fraction
                lanes.append(dict(direction=direction, vertical_quadrature=kr, neighbor=neighbor, **summary))
                if compare_saved_coefficients:
                    saved = data["Ai_bx" if direction == "x" else "Ai_by"][2:-2, 2:-2, :-1, neighbor, kr]
                    reconstructed = taper * slope * wet
                    coefficient_checks.append(dict(field="Ai_bx" if direction == "x" else "Ai_by",
                                                   neighbor=neighbor, vertical_quadrature=kr,
                                                   maximum_absolute_error=float(np.max(abs(saved - reconstructed))),
                                                   passed=bool(np.allclose(saved, reconstructed,
                                                                          rtol=spec["native_primal_rtol"],
                                                                          atol=spec["native_primal_atol"]))))
    reconstructed_k33 = sums["x"] / (4 * data["dxt"][2:-2, None, None])
    reconstructed_k33 += sums["y"] / (4 * data["dyt"][None, 2:-2, None] * data["cost"][None, 2:-2, None])
    if compare_saved_coefficients:
        saved = data["K_33"][2:-2, 2:-2, :-1]
        coefficient_checks.append(dict(field="K_33", maximum_absolute_error=float(np.max(abs(saved - reconstructed_k33))),
                                       passed=bool(np.allclose(saved, reconstructed_k33,
                                                              rtol=spec["native_primal_rtol"],
                                                              atol=spec["native_primal_atol"]))))
        assert all(row["passed"] for row in coefficient_checks), coefficient_checks
    return dict(input_slot=int(slot), K33_quadrature_lanes=lanes, saved_coefficient_checks=coefficient_checks,
                other_neutral_quadrature_families_evaluated=False,
                scope="Interior K33 quadrature only, using incoming tracer slot and local EOS derivatives. "
                      "Excluded dry faces and the prescribed surface-zero stencil. No full trajectory schedule.")


def observer_branches(data, areas, edges, thresholds):
    width = data["dzt"] * data["hfacT"][2:-2, 2:-2]
    bottom_depth = width.sum(axis=2)[..., None] - np.cumsum(width, axis=2) + width
    top_depth = bottom_depth - width
    cut = np.any((top_depth[..., None] < edges[None, None, None, 1:-1])
                 & (bottom_depth[..., None] > edges[None, None, None, 1:-1]), axis=-1)
    wet_pair = (width[..., :-1] > 0) & (width[..., 1:] > 0)
    adjacent_cut = cut[..., :-1] | cut[..., 1:]
    rows = []
    for tracer in ("temp", "salt"):
        value = data[tracer][2:-2, 2:-2, :, int(data["tau"])]
        left, right = value[..., :-1], value[..., 1:]
        product = left * right
        outer_margin = 0.5 * (abs(left) + abs(right)) - 1.5 * np.minimum(abs(left), abs(right))
        for region in range(2):
            eligible = wet_pair & adjacent_cut & (areas[region, ..., None] > 0)
            positive = eligible & (product > 0)
            assert np.any(eligible) and np.any(positive)
            rows.append(dict(tracer=tracer, region=region, eligible_cut_adjacent_pairs=int(np.count_nonzero(eligible)),
                             exactly_zero_sign_product=int(np.count_nonzero(eligible & (product == 0))),
                             exactly_on_active_outer_min=int(np.count_nonzero(positive & (outer_margin == 0))),
                             minimum_absolute_active_outer_margin=float(np.min(abs(outer_margin[positive]))),
                             near_outer_min=[dict(threshold=threshold,
                                                  count=int(np.count_nonzero(positive & (abs(outer_margin) <= threshold))))
                                             for threshold in thresholds]))
    return rows


def w_geometry(data, spec):
    lower = np.broadcast_to(data["zt"], data["maskW"].shape)
    upper = np.broadcast_to(np.concatenate((data["zt"][1:], [0.0])), lower.shape)
    interval = np.maximum(upper - np.maximum(lower, -data["ht"][..., None]), 0) * data["maskW"]
    nominal = np.broadcast_to(data["dzw"], lower.shape).copy()
    nominal[..., -1] *= 0.5
    native_convention = np.maximum(nominal - np.maximum(-data["ht"][..., None] - lower, 0), 0) * data["maskW"]
    error = float(np.max(abs(interval - native_convention)))
    passed = bool(np.allclose(interval, native_convention,
                              rtol=spec["native_primal_rtol"], atol=spec["native_primal_atol"]))
    assert passed, error
    return dict(maximum_absolute_interval_error_m=error, passed=passed,
                scope="Independent bed-clipped intervals between nominal tracer centers, with a surface half cell. "
                      "This checks the native W convention, not an alternative partial-cell physical centroid.")


def run():
    assert not OUTPUT.exists(), "Preserve earlier evidence"
    started = time.perf_counter()
    spec = json.loads(SPECIFICATION.read_text())
    prior = json.loads(checked(spec["saved_activity_diagnosis"]).read_text())
    assert prior["status"] == "measured" and prior["original_common_sources_identical"]
    assert not prior["source_maps_equal"]
    for item in spec["numerical_sources"].values():
        checked(item)
    drt, drs, eos_ast = eos_derivatives(spec["numerical_sources"]["eos"])
    with np.load(checked(spec["observation_geometry"])) as archive:
        areas, edges = archive["regions"], archive["depth_edges"]
    with np.load(checked(spec["baseline_activity_arrays"])) as archive:
        input_nsqr = archive["Nsqr"][[0, 29]]
    reports = []
    names = ("temp", "salt", "tau", "taum1", "Nsqr", "dzt", "dzw", "zt", "ht", "maskT", "maskU", "maskV", "maskW",
             "hfacT", "hfacU", "hfacV", "dxu", "dxt", "dyu", "dyt", "cost", "cosu", "K_iso", "K_33", "Ai_bx", "Ai_by")
    for index, item in enumerate(spec["boundaries"]):
        with np.load(checked(item["state"])) as archive:
            data = {name: archive[name] for name in names}
        slot = int(data[item["neutral_input_slot_field"]])
        nsqr_equal = bool(np.array_equal(data["Nsqr"][..., slot], input_nsqr[index]))
        assert nsqr_equal, item["label"]
        reports.append(dict(label=item["label"], state=item["state"], input_Nsqr_bitwise=nsqr_equal,
                            neutral=neutral_boundary(data, slot, (drt, drs), spec, item["compare_saved_coefficients"]),
                            observer=observer_branches(data, areas, edges, spec["observer_margin_thresholds"]),
                            native_w_geometry=w_geometry(data, spec)))
    result = dict(status="measured", producer=reference(__file__), specification=reference(SPECIFICATION),
                  parent=spec["saved_activity_diagnosis"], numerical_sources=spec["numerical_sources"],
                  extracted_eos_AST_sha256=eos_ast, boundaries=reports, new_model_steps=0, new_AD_calls=0,
                  original_admission_promoted=False, scope=spec["scope"], seconds=time.perf_counter() - started)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status=result["status"], output=str(OUTPUT), seconds=result["seconds"])))


if __name__ == "__main__":
    run()
