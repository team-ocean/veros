"""Resolve the signed pressure work of the ordinary withheld tracer solve."""

import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-withheld-signed-energy-screen-v1"
L = np.longdouble


def reference(path):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def checked(item):
    path = Path(item["path"])
    assert item == reference(path), path
    return path


def read(item):
    return json.loads(checked(item).read_text())


def column_diffusivity(energy, mxl, N, shear_work, depth, settings):
    viscosity = np.minimum(L(settings["kappaM_max"]), L(settings["c_k"]) * mxl * np.sqrt(energy))
    if settings["enable_Prandtl_tke"]:
        Ri = N / np.maximum(shear_work / np.maximum(L("1e-12"), viscosity), L("1e-12"))
        prandtl = np.clip(6.6 * Ri, 1, 10)
    else:
        prandtl = L(settings["Prandtl_tke0"])
    diffusivity = np.maximum(L(settings["kappaH_min"]), viscosity / prandtl)
    if settings["enable_kappaH_profile"]:
        background = (0.8 + 1.05 / settings["pi"] * np.arctan((-depth - 2500) / 222.2)) * 1e-4
        diffusivity = np.maximum(diffusivity, background)
    return diffusivity


def integrate(tracers, conductance, thickness, sources, dt, mp):
    n = len(thickness)
    matrix = mp.eye(n)
    for j, value in enumerate(conductance):
        transfer = dt * value
        matrix[j, j] += transfer / thickness[j]
        matrix[j + 1, j + 1] += transfer / thickness[j + 1]
        matrix[j, j + 1] -= transfer / thickness[j]
        matrix[j + 1, j] -= transfer / thickness[j + 1]
    states = []
    for old, surface in zip(tracers, sources, strict=True):
        rhs = mp.matrix(old)
        rhs[n - 1] += dt * surface / thickness[-1]
        new = list(mp.lu_solve(matrix, rhs))
        inventory = sum(h * (after - before) for h, after, before in zip(thickness, new, old, strict=True))
        allowance = 500 * mp.mpf(np.finfo(float).eps) * max(mp.mpf(1), sum(h * abs(v) for h, v in zip(thickness, old)))
        assert abs(inventory - dt * surface) <= allowance
        states.append(new)
    return states


def main():
    begin = perf_counter()
    definition = B / f"{STEM}-specification.json"
    spec = json.loads(definition.read_text())
    assert spec["producer"] == reference(__file__)
    for name in ("native_turbulence", "native_tracer_mixing", "reference_arithmetic"):
        checked(spec[name])
    sys.path.insert(0, spec["mpmath_path"])
    import mpmath as mp
    from eos5_column_reference_v2 import exact, finite_energy, functions

    branch = read(spec["branch_diagnosis"])
    assert branch["verified"] and not branch["original_branch_transfers"]
    opening = read(spec["opening"])
    state = read(opening["specification"])["state"]
    with np.load(checked(state), allow_pickle=False) as archive:
        initial = {key: archive[key] for key in ("tau", "Nsqr", "K_diss_v", "maskW", "dzt", "dzw", "zt", "zw", "area_t")}
    with np.load(checked(opening["opening"]), allow_pickle=False) as arrays:
        actual = dict(arrays)
    settings = read(spec["settings"])["response_settings"]
    assert not settings["enable_partial_cells"] and not settings["enable_idemix"]
    tau = int(initial["tau"])
    results = {}
    with mp.workdps(75):
        arithmetic = SimpleNamespace(asarray=lambda x: x, maximum=max, sqrt=mp.sqrt, log=mp.log)
        eos = functions(checked(spec["equation_of_state"]).read_text(), arithmetic)
        dt, rho = (exact(settings[key]) for key in ("dt_tracer", "rho_0"))
        for i, (side, xy) in enumerate(zip(("west", "east"), ((29, 5), (30, 5)), strict=True)):
            wet = initial["maskW"][xy]
            k = int(np.flatnonzero(wet)[0])
            elevation = initial["zt"][wet]
            h = list(map(exact, initial["dzt"][wet]))
            w = list(map(exact, initial["dzw"][wet]))
            weight = w[:-1] + [w[-1] / 2]
            pressure = list(map(exact, abs(elevation)))
            area = exact(initial["area_t"][xy])
            energy = actual["turbulence"][i, wet].astype(L)
            K = column_diffusivity(
                energy, actual["native_mixing_length"][i, wet].astype(L),
                initial["Nsqr"][xy][wet, tau].astype(L), initial["K_diss_v"][xy][wet].astype(L),
                initial["zw"][wet].astype(L), settings,
            )
            conductance = [exact(value) / width for value, width in zip(K[:-1], w[:-1], strict=True)]
            tracers = [list(map(exact, actual[name][i, wet])) for name in ("temp", "salt")]
            fluxes = [exact(actual[name][i]) for name in ("surface_temperature_flux", "surface_salinity_flux")]
            zero = [mp.mpf(0)] * 2
            closed = integrate(tracers, conductance, h, zero, dt, mp)
            forced = integrate(tracers, conductance, h, fluxes, dt, mp)
            surface_only = integrate(tracers, [mp.mpf(0)] * len(conductance), h, fluxes, dt, mp)
            closed_cost = finite_energy(*tracers, *closed, pressure, h, rho, area, eos)
            forced_cost = finite_energy(*surface_only, *forced, pressure, h, rho, area, eos)
            inverted = [level - k for level in branch["columns"][side]["negative_wet_interfaces"]]
            selected = [value if j in inverted else mp.mpf(0) for j, value in enumerate(conductance)]
            isolated = integrate(tracers, selected, h, zero, dt, mp)
            inversion_work = finite_energy(*tracers, *isolated, pressure, h, rho, area, eos)
            stock = rho * area * sum(exact(value) * width for value, width in zip(energy, weight, strict=True))
            results[side] = dict(
                isolated_inverted_interface_pressure_work_J=float(inversion_work),
                sealed_column_pressure_work_J=float(closed_cost),
                pressure_work_beyond_surface_only_J=float(forced_cost),
                incoming_turbulence_J=float(stock),
                sealed_column_work_relative_to_incoming_stock=float(closed_cost / stock),
                isolated_interfaces=branch["columns"][side]["negative_wet_interfaces"],
            )
    result = dict(
        verified=True,
        specification=reference(definition),
        original_transfer_admitted=False,
        columns=results,
        scope="The fixed measured native opening and original tracer clocks. Positive pressure "
              "work consumes energy and negative pressure work releases it. The implicit tracer "
              "solves check inventories. These diagnostic pressure terms do not include kinetic "
              "sources, turbulent dissipation, or the original full energy acceptance.",
        seconds=perf_counter() - begin,
    )
    with (B / f"{STEM}.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
