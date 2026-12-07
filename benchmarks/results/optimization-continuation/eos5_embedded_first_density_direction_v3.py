"""Differentiate the compensated equation-of-state fields carried to step two."""

from functools import cache
import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-first-density-direction-v3"
CELLS = ((29, 5), (30, 5))


def reference(path):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def checked(item):
    value = Path(item["path"])
    assert reference(value) == item, value
    return value


def load(item):
    return json.loads(checked(item).read_text())


def calculate(cell, pressure, widths, rho_scale, eos, mp):
    rho, enthalpy, dht, dhs = (eos[key] for key in ("gsw_rho", "gsw_dyn_enthalpy", "gsw_dHdT", "gsw_dHdS"))
    result = {key: [] for key in ("rho", "rho_low", "Hd", "Hd_low", "prho", "int_drhodT", "int_drhodS",
                                 "Nsqr", "Nsqr_low")}

    def value_and_low(function, s, t, low_s, low_t, p):
        return function(s, t, p), mp.diff(lambda z: function(s + z * low_s, t + z * low_t, p), mp.mpf(0))

    for j, (s, t, sl, tl) in enumerate(cell):
        p = pressure[j]
        density, low_density = value_and_low(rho, s, t, sl, tl, p)
        h, low_h = value_and_low(enthalpy, s, t, sl, tl, p)
        result["rho"].append(density)
        result["rho_low"].append(low_density)
        result["Hd"].append(h)
        result["Hd_low"].append(low_h)
        result["prho"].append(rho(s, t, mp.mpf(0)))
        result["int_drhodT"].append(-mp.mpf(1024) / mp.mpf(9.81) * dht(s, t, p))
        result["int_drhodS"].append(-mp.mpf(1024) / mp.mpf(9.81) * dhs(s, t, p))
        if j + 1 < len(cell):
            upper, low_upper = value_and_low(rho, *cell[j + 1], p)
            result["Nsqr"].append(rho_scale * (upper - density) / widths[j])
            result["Nsqr_low"].append(rho_scale * (low_upper - low_density) / widths[j])
    for key in ("Nsqr", "Nsqr_low"):
        result[key].append(result[key][-1])
    return result


def main():
    begin = perf_counter()
    specification = B / f"{STEM}-specification.json"
    spec = json.loads(specification.read_text())
    assert spec["producer"] == reference(__file__)
    checked(spec["reference_arithmetic"])
    sys.path.insert(0, spec["mpmath_path"])
    import mpmath as mp
    from eos5_column_reference_v2 import exact, functions

    settings = load(spec["settings"])["response_settings"]
    assert settings["eq_of_state_type"] == 5 and settings["enable_conserve_energy"]
    seeds = load(spec["first_seed"])
    assert seeds["first_prognostic_seed_verified"] and not seeds["actual_second_opening_derivative_verified"]
    with np.load(checked(seeds["directions"]), allow_pickle=False) as archive:
        tracer_directions = {key: archive[key] for key in ("temp_high", "salt_high", "temp_low", "salt_low")}
    samples, native, geometry = {}, {}, {}
    inputs = ("salt", "temp", "salt_low", "temp_low")
    fields = ("rho", "rho_low", "Hd", "Hd_low", "prho", "int_drhodT", "int_drhodS", "Nsqr", "Nsqr_low")
    for beta, item in spec["first_runs"].items():
        run = load(item)
        assert run["first_common_native_correction_verified"] and run["status"] == "verified"
        with np.load(checked(run["completed_state"]), allow_pickle=False) as state:
            tau = int(state["tau"])
            samples[beta], native[beta] = {}, {}
            for xy in CELLS:
                bottom = int(state["kbot"][xy]) - 1
                wet = slice(bottom, None)
                samples[beta][xy] = np.stack([state[key][xy][wet, tau] for key in inputs], axis=1)
                values = {}
                for key in fields:
                    cell = state[key][xy]
                    values[key] = cell[wet, tau] if cell.ndim == 2 else cell[wet]
                native[beta][xy] = values
                if beta == "0":
                    geometry[xy] = (bottom, np.abs(state["zt"][wet]), state["dzw"][wet])
    shape = tracer_directions["temp_high"].shape
    directions = {key: np.zeros(shape) for key in fields}
    checks = {}
    baseline_misses = []
    with mp.workdps(75):
        backend = SimpleNamespace(asarray=lambda x: x, maximum=max, sqrt=mp.sqrt, log=mp.log)
        eos = functions(checked(spec["equation_of_state"]).read_text(), backend)
        rho_scale = -exact(settings["grav"]) / exact(settings["rho_0"])
        for xy in CELLS:
            bottom, levels, widths = geometry[xy]
            pressure = list(map(exact, levels))
            widths = list(map(exact, widths))
            data = {beta: [tuple(map(exact, row)) for row in sample[xy]] for beta, sample in samples.items()}
            assert all(s > mp.mpf(".1") and t > -12 for value in data.values() for s, t, _, _ in value)
            original = {beta: calculate(value, pressure, widths, rho_scale, eos, mp) for beta, value in data.items()}
            # Include both the derivative of each high value and the
            # Hessian term from differentiating its retained low correction.
            changes = list(zip(*(tracer_directions[key][xy][bottom:] for key in (
                "salt_high", "temp_high", "salt_low", "temp_low"
            )), strict=True))
            seeds = [tuple(map(exact, row)) for row in changes]

            @cache
            def displaced(radius):
                moved = [tuple(x + radius * dx for x, dx in zip(row, seed, strict=True))
                         for row, seed in zip(data["0"], seeds, strict=True)]
                return calculate(moved, pressure, widths, rho_scale, eos, mp)

            for beta in data:
                for key in fields:
                    observed = list(map(exact, native[beta][xy][key]))
                    reference_values = original[beta][key]
                    if key.endswith("_low"):
                        scale = max(map(abs, reference_values))
                        tolerance = 500 * exact(np.finfo(float).eps) * scale
                    else:
                        tolerance = 500 * exact(np.finfo(float).eps) * max(mp.mpf(1), max(map(abs, reference_values)))
                    error = max(abs(a - b) for a, b in zip(observed, reference_values, strict=True))
                    if error > tolerance:
                        baseline_misses.append(dict(cell=xy, control=beta, field=key,
                                                    absolute_error=float(error), bound=float(tolerance)))
            slopes = {
                key: [mp.diff(lambda z: displaced(z)[key][j], mp.mpf(0)) for j in range(len(pressure))]
                for key in fields
            }
            cell_checks = {}
            for key, slope in slopes.items():
                directions[key][xy][bottom:] = list(map(float, slope))
                if key.endswith("_low"):
                    continue
                low_key = key + "_low"
                observed = {}
                if low_key in slopes:
                    slope = [a + b for a, b in zip(slope, slopes[low_key], strict=True)]
                for h in ("0.001", "0.0003"):
                    plus, minus = original[h], original["-" + h]
                    effect = []
                    for j in range(len(pressure)):
                        change = plus[key][j] - minus[key][j]
                        if low_key in slopes:
                            change += plus[low_key][j] - minus[low_key][j]
                        effect.append(change / (2 * mp.mpf(h)))
                    difference = max(abs(a - b) for a, b in zip(effect, slope, strict=True))
                    magnitude = max(map(abs, effect))
                    assert difference <= mp.mpf(".002") * magnitude, (xy, key, h)
                    observed[h] = float(difference / magnitude) if magnitude else 0.0
                cell_checks[key] = observed
            checks[str(xy)] = cell_checks
    failed_fields = {row["field"] for row in baseline_misses}
    assert not failed_fields & {"rho", "rho_low", "Nsqr", "Nsqr_low", "prho"}
    direction = B / f"{STEM}-directions.npz"
    with direction.open("xb") as stream:
        np.savez_compressed(stream, **directions)
    result = dict(
        verified=True,
        first_rotated_pressure_and_stratification_direction_verified=True,
        independent_equation_of_state_directions_verified_against_exact_reconstruction=True,
        all_native_diagnostic_baselines_reproduced=not baseline_misses,
        native_diagnostic_baseline_misses=baseline_misses,
        actual_second_opening_derivative_verified=False,
        two_step_mixing_tangent_accepted=False,
        specification=reference(specification),
        directions=reference(direction),
        centered_relative_errors=checks,
        seconds=perf_counter() - begin,
        peak_memory_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        scope="Independent mathematical EOS directions pass both original scales. The frozen rotated "
              "pressure and stratification values also pass the native baseline reconstruction. The "
              "same baseline check records enthalpy diagnostic misses separately. Those fields need "
              "their native energy-budget verification before the second mixing derivative.",
    )
    assert result["peak_memory_mib"] <= spec["budget"]["process_memory_mib"]
    with (B / f"{STEM}.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
