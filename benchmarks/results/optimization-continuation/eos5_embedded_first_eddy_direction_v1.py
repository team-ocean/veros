"""Differentiate the saved first-step eddy donor balance at fixed native forcing."""

import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import mpmath as mp
import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-first-eddy-direction-v1"
CELLS = ((29, 5), (30, 5))
L = np.longdouble
EPS = np.finfo(float).eps


def reference(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def checked(item):
    path = Path(item["path"])
    assert item == reference(path), path
    return path


def load(item):
    return json.loads(checked(item).read_text())


def minimum(a, b):
    value, slope = a
    cap, cap_slope = b
    assert np.all((value != cap) | (slope == cap_slope)), "active viscosity boundary"
    return np.minimum(value, cap), np.where(value < cap, slope, cap_slope)


def maximum(a, b):
    value, slope = minimum((-a[0], -a[1]), (-b[0], -b[1]))
    return -value, -slope


def viscosity(energy, mask, stability, thickness, settings, controlled):
    speed = np.sqrt(np.maximum(energy, 0))
    speed_direction = speed / 2 if controlled else np.zeros_like(speed)
    speed_direction = np.where(mask, speed_direction, 0)
    stratification = np.sqrt(np.maximum(L("1e-12"), stability))
    scale = np.sqrt(L(2)) * mask / stratification
    length, direction = scale * speed, scale * speed_direction
    for j in range(len(speed) - 2, -1, -1):
        length[j], direction[j] = minimum(
            (length[j], direction[j]), (length[j + 1] + thickness[j + 1], direction[j + 1])
        )
    least = L(settings["mxl_min"])
    length[-1], direction[-1] = minimum((length[-1], direction[-1]), (least + thickness[-1], 0))
    for j in range(1, len(speed)):
        length[j], direction[j] = minimum(
            (length[j], direction[j]), (length[j - 1] + thickness[j], direction[j - 1])
        )
    length, direction = maximum((length, direction), (least, 0))
    ck = L(settings["c_k"])
    capped = minimum((ck * length * speed, ck * (direction * speed + length * speed_direction)),
                     (L(settings["kappaM_max"]), 0))
    return maximum(capped, (L(settings["kappaM_min"]), 0))


def exact(values):
    return [mp.mpf(float(value)) for value in values]


def diffusion_operator(upper, width):
    matrix = mp.matrix(len(width))
    for j, coefficient in enumerate(upper[:-1]):
        matrix[j, j] += coefficient / width[j]
        matrix[j, j + 1] -= coefficient / width[j]
        matrix[j + 1, j] -= coefficient / width[j + 1]
        matrix[j + 1, j + 1] += coefficient / width[j + 1]
    return matrix


def main():
    begin = perf_counter()
    spec_path = B / f"{STEM}-specification.json"
    spec = json.loads(spec_path.read_text())
    assert spec["producer"] == reference(__file__)
    for item in spec["native_sources"]:
        checked(item)
    settings = load(spec["settings"])["response_settings"]
    assert settings["tke_mxl_choice"] == 2
    with np.load(checked(spec["archive"]), allow_pickle=False) as saved:
        initial = {key: saved[key] for key in ("tau", "tke", "eke", "maskW", "Nsqr", "dzt", "kbot", "area_t")}
    field_keys = ["rhs", "width", "delta", "coefficient", "forcing"]
    captures = {}
    rates = {}
    for name, item in spec["eddy_runs"].items():
        result = load(item)
        assert result["status"] == "verified" and result["compensated_first_common_eddy_verified"]
        assert result["control"] == float(name)
        with np.load(checked(result["boundaries"]), allow_pickle=False) as saved:
            captures[name] = {key: saved["eddy_system_paired_" + key] for key in field_keys}
            captures[name]["viscosity"] = np.stack([saved["friction_open_viscosity"][xy] for xy in CELLS])
            rates[name] = saved["eddy_stock_comparison_active_rate"]
    baseline = captures["0"]
    assert all(np.array_equal(sample[key], baseline[key]) for sample in captures.values()
               for key in ("rhs", "width", "coefficient", "forcing"))
    orientation = {}
    diagnostics = {}
    tau = int(initial["tau"])
    thickness = initial["dzt"].astype(L)
    dt_tracer, dt_mom = (settings[key] for key in ("dt_tracer", "dt_mom"))
    with mp.workdps(70):
        for i, (x, y) in enumerate(CELLS):
            side = ("west", "east")[i]
            start = int(initial["kbot"][x, y]) - 1
            energy = initial["tke"][x, y, :, tau].astype(L)
            mask = initial["maskW"][x, y]
            stability = initial["Nsqr"][x, y, :, tau].astype(L)
            for name, boundary in captures.items():
                active = energy.copy()
                if i == 0:
                    active[mask] *= np.exp(float(name))
                mu, _ = viscosity(active, mask, stability, thickness, settings, i == 0)
                scale = np.maximum(abs(mu), EPS)
                assert np.all(abs(mu - boundary["viscosity"][i]) <= 20 * EPS * scale), (side, name)
                assembled = dt_tracer * settings["alpha_eke"] * (mu[:-1] + mu[1:]) / (2 * thickness[1:])
                assert np.all(abs(assembled[start:] - boundary["delta"][i, start:-1])
                              <= 40 * EPS * np.maximum(abs(assembled[start:]), EPS)), (side, name)
            _, dmu = viscosity(energy, mask, stability, thickness, settings, i == 0)
            ddelta = dt_tracer * settings["alpha_eke"] * (dmu[:-1] + dmu[1:]) / (2 * thickness[1:])
            width = exact(baseline["width"][i, start:])
            delta = exact(baseline["delta"][i, start:])
            assert delta[-1] == 0
            loss = exact(baseline["coefficient"][i, start:])
            forcing = exact(baseline["forcing"][i, start:])
            eddy = exact(initial["eke"][x, y, start:, tau])
            matrix = mp.eye(len(width)) + diffusion_operator(delta, width)
            for j, rate in enumerate(loss):
                matrix[j, j] += dt_mom * rate
            rhs = mp.matrix([x + dt_tracer * f for x, f in zip(eddy, forcing, strict=True)])
            stock = mp.lu_solve(matrix, rhs)
            derivative_matrix = diffusion_operator(exact(ddelta[start:]) + [mp.mpf(0)], width)
            stock_direction = mp.lu_solve(matrix, -(derivative_matrix * stock))
            supply = [rate * value for rate, value in zip(loss, stock, strict=True)]
            supply_direction = [rate * value for rate, value in zip(loss, stock_direction, strict=True)]
            weight = [mp.mpf(settings["rho_0"]) * float(initial["area_t"][x, y]) * dt_mom * w for w in width]
            baseline_error = sum(w * abs(a - b) for w, a, b in zip(
                weight, supply, exact(rates["0"][i, start:]), strict=True
            ))
            assert baseline_error <= mp.mpf(".01"), (side, str(baseline_error))
            errors = {}
            for radius in ("0.001", "0.0003"):
                plus, minus = (exact(rates[key][i, start:]) for key in (radius, "-" + radius))
                centered = [(a - b) / (2 * mp.mpf(radius)) for a, b in zip(plus, minus, strict=True)]
                expected = sum(w * abs(a) for w, a in zip(weight, centered, strict=True))
                error = sum(w * abs(a - b) for w, a, b in zip(weight, centered, supply_direction, strict=True))
                assert error <= mp.mpf(".002") * expected, (side, radius, str(error))
                errors[radius] = float(error / expected) if expected else 0.0
            orientation[side] = {
                "first_wet_index": start,
                "implicit_eddy_stock_direction": list(map(float, stock_direction)),
                "paired_eddy_loss_rate_direction": list(map(float, supply_direction)),
            }
            diagnostics[side] = {
                "baseline_work_error_J": float(baseline_error),
                "centered_weighted_direction_error_fraction": errors,
            }
    result = dict(
        verified=True,
        first_local_eddy_supply_direction_verified=True,
        native_rollout_sensitivity_verified=False,
        specification=reference(spec_path),
        direction=orientation,
        diagnostics=diagnostics,
        scope="Derivative of the compensated implicit eddy donor and delivered rate at the first "
              "opening, with the measured forcing, loss coefficient and wet geometry held fixed.",
        seconds=perf_counter() - begin,
        peak_memory_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    assert result["peak_memory_mib"] < spec["budget"]["process_memory_mib"]
    with (B / f"{STEM}.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
