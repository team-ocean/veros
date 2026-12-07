"""Recover second-opening tracer work from saved transport and neutral operators."""

import ast
import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-second-tracer-oracle-v1"
L = np.longdouble
EPS = np.finfo(float).eps
CELLS = ((29, 5), (30, 5))


def reference(path):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def checked(item):
    path = Path(item["path"])
    assert item == reference(path), path
    return path


def load(item):
    return json.loads(checked(item).read_text())


def arrays(item):
    with np.load(checked(item), allow_pickle=False) as saved:
        return dict(saved)


def original_stencils(path):
    def allocate(dimensions, axes):
        return np.zeros(tuple(dimensions[axis] for axis in axes), dtype=L)

    def update(array, where, value):
        result = array.copy()
        result[where] = value
        return result

    def update_add(array, where, value):
        result = array.copy()
        result[where] += value
        return result

    def pad(array):
        return np.pad(array, ((0, 0), (0, 0), (1, 1)), mode="edge")

    tree = ast.parse(path.read_text(), str(path))
    names = ("_calc_tracer_fluxes", "_calc_explicit_part")
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(functions) == len(names)
    for node in functions:
        node.decorator_list = []
    namespace = dict(
        npx=np, allocate=allocate, update=update, update_add=update_add, at=np.s_,
        utilities=SimpleNamespace(pad_z_edges=pad), runtime_settings=SimpleNamespace(pyom_compatibility_mode=False),
    )
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace[names[0]], namespace[names[1]]


def reconstruct(spec, settings, stencils, mp, exact):
    fluxes, divergence = stencils
    expected = {}
    geometry = None
    dt = exact(settings["dt_tracer"])
    alpha = exact(settings["AB_eps"])
    state_fields = (
        "K_11", "K_22", "K_33", "K_iso", "K_gm", "Ai_ez", "Ai_nz", "Ai_bx", "Ai_by",
        "dzt", "dzw", "dxt", "dyt", "dxu", "dyu", "cost", "cosu", "area_t", "zt", "maskT", "kbot",
    )
    maximum_storage_steps = 0.0
    for beta, records in spec["controls"].items():
        opened = load(records["opening"])
        completed = load(records["live"])
        assert opened["next_opening_transport_verified"] and completed["two_common_native_steps_verified"]
        prior = arrays(opened["accepted_state"])
        captured = arrays(opened["next_opening"])
        tau, old = (int(prior[name]) for name in ("tau", "taum1"))
        with np.load(checked(completed["completed_state"]), allow_pickle=False) as archive:
            current = {key: archive[key] for key in state_fields}
            tendency = {key: archive["d" + key] for key in ("temp", "salt")}
            recent = int(archive["taum1"])
            assert recent == tau and int(archive["taup1"]) == old
        assert int(prior["taup1"]) != tau
        shape = current["maskT"].shape
        n = current["dzt"].size
        variables = {key: value.astype(L) if value.dtype.kind == "f" else value for key, value in current.items()}
        state = SimpleNamespace(variables=SimpleNamespace(tau=tau, **variables),
                                settings=SimpleNamespace(**settings), dimensions=dict(zip(("xt", "yt", "zt"), shape)))
        if beta == "0":
            geometry = current
        expected[beta] = {xy: [] for xy in CELLS}
        for j, name in enumerate(("temp", "salt")):
            tracer = prior[name].astype(L)
            symmetric = divergence(state, *fluxes(state, tracer, variables["K_iso"], L(0), iso=True))
            skew = divergence(state, *fluxes(state, tracer, L(0), variables["K_gm"], iso=False))
            for x, y in CELLS:
                bottom = int(current["kbot"][x, y]) - 1
                wet = slice(bottom, n)
                size = n - bottom
                h = list(map(exact, current["dzt"][wet]))
                raw = list(map(exact, tracer[x, y, wet, tau]))
                recent_adv = list(map(exact, tendency[name][x, y, wet, tau]))
                prior_adv = list(map(exact, tendency[name][x, y, wet, old]))
                explicit = list(map(exact, symmetric[x, y, wet]))
                rhs = mp.matrix([
                    value + dt * ((mp.mpf("1.5") + alpha) * a - (mp.mpf(".5") + alpha) * b + c)
                    for value, a, b, c in zip(raw, recent_adv, prior_adv, explicit, strict=True)
                ])
                operator = mp.eye(size)
                for k in range(size - 1):
                    z = bottom + k
                    conductance = dt * exact(current["K_33"][x, y, z]) / exact(current["dzw"][z])
                    operator[k, k] += conductance / h[k]
                    operator[k, k + 1] -= conductance / h[k]
                    operator[k + 1, k] -= conductance / h[k + 1]
                    operator[k + 1, k + 1] += conductance / h[k + 1]
                solved = mp.lu_solve(operator, rhs)
                final = [value + dt * exact(increment) for value, increment in zip(solved, skew[x, y, wet], strict=True)]
                high = captured["prevertical_high"][j, x, y, wet]
                for value, saved in zip(final, high, strict=True):
                    error = abs(value - exact(saved))
                    assert error <= 500 * exact(EPS) * max(mp.mpf(1), abs(exact(saved))), (beta, name, x, y)
                    maximum_storage_steps = max(maximum_storage_steps, float(error / exact(abs(np.spacing(saved)))))
                expected[beta][x, y].append([
                    value + exact(low) for value, low in zip(final, captured["prevertical_low"][j, x, y, wet], strict=True)
                ])
    return expected, geometry, maximum_storage_steps


def main():
    begin = perf_counter()
    definition = B / f"{STEM}-specification.json"
    spec = json.loads(definition.read_text())
    assert spec["producer"] == reference(__file__)
    checked(spec["reference_arithmetic"])
    sys.path.insert(0, spec["mpmath_path"])
    import mpmath as mp
    from eos5_column_reference_v2 import exact, finite_energy, functions

    diagnostic = load(spec["original_tracer_test"])
    assert diagnostic["status"] == "verified" and not diagnostic["second_tracer_pressure_direction_verified"]
    slopes = arrays(diagnostic["directions"])
    settings = load(spec["settings"])["response_settings"]
    assert settings["enable_neutral_diffusion"] and settings["enable_skew_diffusion"]
    assert not any(settings[name] for name in (
        "enable_partial_cells", "enable_hor_diffusion", "enable_biharmonic_mixing", "enable_tempsalt_sources"
    ))
    taup1 = int(arrays(load(spec["controls"]["0"]["opening"])["accepted_state"])["taup1"])
    stencils = original_stencils(checked(spec["neutral_source"]))
    rows = {}
    with mp.workdps(75):
        backend = SimpleNamespace(asarray=lambda x: x, maximum=max, sqrt=mp.sqrt, log=mp.log)
        eos = functions(checked(spec["equation_of_state"]).read_text(), backend)
        recovered, geometry, storage_steps = reconstruct(spec, settings, stencils, mp, exact)
        for x, y in CELLS:
            indices = geometry["maskT"][x, y]
            pressure = abs(geometry["zt"][indices])
            thickness = geometry["dzt"][indices]
            area = exact(geometry["area_t"][x, y])
            rho = exact(settings["rho_0"])
            base = recovered["0"][x, y]

            def work(change):
                endpoint = [[a + b for a, b in zip(old, delta, strict=True)]
                            for old, delta in zip(base, change, strict=True)]
                return finite_energy(*base, *endpoint, pressure, thickness, rho, area, eos)

            tests = {}
            for radius in ("0.001", "0.0003"):
                observed = [[(a - b) / 2 for a, b in zip(p, m, strict=True)] for p, m in zip(
                    recovered[radius][x, y], recovered["-" + radius][x, y], strict=True
                )]
                predicted = [[mp.mpf(radius) * exact(v) for v in slopes[name][x, y, indices, taup1]]
                             for name in ("temp", "salt")]
                measured_work = work(observed)
                error = abs(work(predicted) - measured_work)
                limit = mp.mpf(".01") + mp.mpf(".002") * abs(measured_work)
                raw = diagnostic["comparisons"][str((x, y))]["scales"][radius]
                tests[radius] = dict(
                    pressure_work_J=float(measured_work),
                    discrepancy_J=float(error),
                    original_work_limit_J=float(limit),
                    reconstruction_passed=bool(error <= limit),
                    original_binary64_comparison_passed=raw["original_tracer_check_passed"],
                )
            rows[str((x, y))] = tests
    result = dict(
        verified=True,
        tracer_direction_passed_independent_saved_tendency_replay=all(
            row["reconstruction_passed"] for cell in rows.values() for row in cell.values()
        ),
        original_binary64_pressure_comparison_passed=False,
        two_step_mixing_tangent_accepted=False,
        specification=reference(definition),
        endpoint_reconstruction_maximum_input_spacing=storage_steps,
        comparisons=rows,
        scope="The conditional replay uses observed native centered advection tendencies and neutral "
              "coefficients in independent higher-precision explicit updates and a wet linear solve. "
              "The signed pressure comparison keeps its original tolerance and its binary64 failure.",
        seconds=perf_counter() - begin,
        peak_memory_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    assert result["peak_memory_mib"] <= spec["budget"]["process_memory_mib"]
    with (B / f"{STEM}.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
