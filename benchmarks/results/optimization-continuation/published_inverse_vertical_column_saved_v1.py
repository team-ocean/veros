"""Reproduce the native wet-column solves and isolate four input blocks."""

from decimal import Decimal as D, localcontext
from itertools import combinations
import json
from math import comb
from pathlib import Path

from published_directional_ordinary_v1 import read
from published_directional_v1 import ROOT, sha256
from published_inverse_ordinary_v1 import fixed_inputs
from published_inverse_vertical_column_v1 import PREFIX, fixed_evidence


BLOCKS = ("geometry", "diffusivity", "incoming_temperature", "surface_flux")


def exact(values):
    return tuple(D.from_float(value) for value in values)


def solve_dense(matrix, rhs):
    a = [list(row) + [entry] for row, entry in zip(matrix, rhs, strict=True)]
    n = len(a)
    for k in range(n):
        assert a[k][k] > 0
        for i in range(k + 1, n):
            ratio = a[i][k] / a[k][k]
            if ratio:
                a[i][k:] = [x - ratio * y for x, y in zip(a[i][k:], a[k][k:], strict=True)]
    sol = [D(0)] * n
    for i in range(n - 1, -1, -1):
        sol[i] = (a[i][-1] - sum(a[i][j] * sol[j] for j in range(i + 1, n))) / a[i][i]
    return sol


def solve(blocks, dt):
    h, dz = blocks["geometry"]
    kappa = blocks["diffusivity"]
    temp = blocks["incoming_temperature"]
    source = dt * blocks["surface_flux"]
    n = len(h)
    matrix = [[D(0) for _ in range(n)] for _ in range(n)]
    rhs = [D(0)] * n
    for k, width in enumerate(h):
        assert width > 0
        matrix[k][k] = width
    for k, (kappa_level, spacing) in enumerate(zip(kappa, dz, strict=True)):
        assert kappa_level >= 0 and spacing > 0
        conductance = dt * kappa_level / spacing
        matrix[k][k] += conductance
        matrix[k + 1][k + 1] += conductance
        matrix[k][k + 1] = matrix[k + 1][k] = -conductance
        explicit = conductance * (temp[k + 1] - temp[k])
        rhs[k] += explicit
        rhs[k + 1] -= explicit
    rhs[-1] += source
    increment = solve_dense(matrix, rhs)
    assert max(abs(sum(a * x for a, x in zip(row, increment, strict=True)) - b)
               for row, b in zip(matrix, rhs, strict=True)) < D("1e-50")
    assert abs(sum(width * inc for width, inc in zip(h, increment, strict=True)) - source) < D("1e-50")
    return increment


def inputs(row, dt, eps, tolerance):
    start = row["kbot"] - 1
    old = exact(row["old_temperature"])
    assert 0 <= start < len(old) and row["maskT"] == [i >= start for i in range(len(old))]
    temperature_advance = (
        old, exact(row["advection_current"]), exact(row["advection_previous"]), exact(row["dtemp_iso"])
    )
    before_mixing = tuple(t + dt * ((D("1.5") + eps) * ac - (D("0.5") + eps) * ap + iso)
                          for t, ac, ap, iso in zip(*temperature_advance, strict=True))[start:]
    native = tuple(dt * value for value in exact(row["dtemp_vmix"])[start:])
    final = exact(row["final_temperature"])[start:]
    error = max(abs(t + update - f) for t, update, f in zip(before_mixing, native, final, strict=True))
    assert error <= tolerance
    h = tuple(z * f for z, f in zip(exact(row["dzt"])[start:], exact(row["hfacT"])[start:], strict=True))
    dz = exact(row["dzw"])[start:-1]
    blocks = dict(geometry=(h, dz), diffusivity=exact(row["kappaH"])[start:-1],
                  incoming_temperature=before_mixing, surface_flux=D.from_float(row["forc_temp_surface"]))
    return start, blocks, native, error


def allocate(base, perturbed, dt, level):
    subsets = [frozenset(names) for n in range(len(BLOCKS) + 1) for names in combinations(BLOCKS, n)]
    values = {subset: solve({name: (perturbed if name in subset else base)[name] for name in BLOCKS}, dt)[level]
              for subset in subsets}
    size = len(BLOCKS)
    attribution = {
        name: sum((values[subset | {name}] - values[subset]) / (size * comb(size - 1, len(subset)))
                  for subset in subsets if name not in subset)
        for name in BLOCKS
    }
    difference = values[frozenset(BLOCKS)] - values[frozenset()]
    assert abs(sum(attribution.values()) - difference) < D("1e-55")
    return attribution


def main(output):
    names = (f"{PREFIX}-specification.json", f"{PREFIX}/result.json", f"{PREFIX}-guard.json")
    spec, raw, guard = [read(name) for name in names]
    ordinary_spec, _, _, _, budget, daily = fixed_evidence(spec)
    source, _, _ = fixed_inputs(ordinary_spec)
    assert raw["status"] == "verified_native_column_capture" and "returncode" not in guard
    assert raw["runtime"] == source["runtime"] and guard["public_head"] == source["published_research_head"]
    assert guard["gpu_extension_sha256"] == source["gpu_extension_sha256"]
    assert sha256(ROOT / "published_inverse_vertical_column_v1.py") == raw["producer_sha256"] == spec["producer_sha256"]
    assert raw["new_ocean_steps"] == spec["budget"]["native_steps"] and raw["new_ocean_products"] == 0
    assert raw["target"] == budget["largest_signed_operator_cells"][0]
    assert raw["paths"].keys() == daily["paths"].keys()
    assert all(row["replay_days"] == spec["replay_days"] and list(map(int,row["captures"])) == spec["capture_days"]
               for row in raw["paths"].values())
    with localcontext() as context:
        context.prec = 65
        dt, eps = D(raw["dt"]), D.from_float(raw["settings"]["AB_eps"])
        tolerance = D(str(spec["increment_atol_k"]))
        max_pre, max_native = D(0), D(0)
        estimates = {}
        for day in spec["capture_days"]:
            packs = {label: inputs(row["captures"][str(day)], dt, eps, tolerance) for label, row in raw["paths"].items()}
            assert len({item[0] for item in packs.values()}) == 1
            level = raw["level"] - packs["base"][0]
            assert level >= 0
            per_path, native_values = {}, {}
            for label, (_, blocks, native, input_error) in packs.items():
                calc = solve(blocks, dt)
                max_pre = max(max_pre, input_error)
                max_native = max(max_native, max(abs(a - b) for a, b in zip(calc, native, strict=True)))
                assert max_native <= tolerance
                native_values[label] = native[level]
                if label != "base":
                    per_path[label] = allocate(packs["base"][1], blocks, dt, level)
            per_radius = []
            for radius in ordinary_spec["radii"]:
                plus, minus = [format(sign * radius, ".0e") for sign in (1, -1)]
                denominator = 2 * D.from_float(radius)
                entry = {name: (per_path[plus][name] - per_path[minus][name]) / denominator for name in BLOCKS}
                entry["native"] = (native_values[plus] - native_values[minus]) / denominator
                assert abs(sum(entry[name] for name in BLOCKS) - entry["native"]) < D("1e-9")
                per_radius.append(entry)
            gap = {name: per_radius[0][name] - per_radius[1][name] for name in (*BLOCKS, "native")}
            estimates[day] = dict(by_radius=per_radius, gap=gap)
        active_days = [day for day in spec["capture_days"] if day >= budget["largest_daily_change"]["day"]]
        cumulative = {name: sum(estimates[day]["gap"][name] for day in active_days) for name in (*BLOCKS,"native")}
        assert abs(cumulative["native"]) > D("1e-8")
        shares = {name: cumulative[name] / cumulative["native"] for name in BLOCKS}
        leading = max(shares, key=shares.get)
        dominant = leading if shares[leading] >= D(str(spec["dominance_fraction"])) else None
        result = dict(
            status="verified_independent_column_attribution",
            column=raw["target"], level=raw["level"], capture_days=spec["capture_days"],
            attribution_days=active_days, replayed_paths=len(raw["paths"]),
            max_pre_mixing_reconstruction_error_k=float(max_pre), max_native_increment_error_k=float(max_native),
            gap_k_per_unit_control_by_day={day: {name: float(value) for name, value in item["gap"].items()}
                                         for day, item in estimates.items()},
            centered_k_per_unit_control_by_day_and_radius={
                day: [{name: float(value) for name, value in row.items()} for row in item["by_radius"]]
                for day, item in estimates.items()
            },
            cumulative_gap_k_per_unit_control={name: float(value) for name, value in cumulative.items()},
            attribution_shares={name: float(value) for name, value in shares.items()}, dominant_block=dominant,
            guarded_seconds=guard["resource_budget"]["seconds"], native_steps=raw["new_ocean_steps"], native_products=0,
            sources={name: sha256(ROOT / name) for name in (*names, spec["budget_decision"])},
            verifier_sha256=sha256(Path(__file__)),
        )
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print({name: result[name] for name in (
        "status", "max_native_increment_error_k", "cumulative_gap_k_per_unit_control", "attribution_shares", "dominant_block")})


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
