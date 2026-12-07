"""Distinguish the withheld pressure-density inversion from the native length cap."""

import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-withheld-branch-diagnosis-v1"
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


def native_length(energy, stratification, wet, thickness, floor):
    raw = np.sqrt(2 * np.maximum(energy, 0) / np.maximum(L("1e-12"), stratification)) * wet
    capped = raw.copy()
    for k in range(len(raw) - 2, -1, -1):
        capped[k] = min(capped[k], capped[k + 1] + thickness[k + 1])
    capped[-1] = min(capped[-1], L(floor) + thickness[-1])
    for k in range(1, len(raw)):
        capped[k] = min(capped[k], capped[k - 1] + thickness[k])
    return raw, np.maximum(capped, floor)


def main():
    start = perf_counter()
    path = B / f"{STEM}-specification.json"
    spec = json.loads(path.read_text())
    assert spec["producer"] == reference(__file__)
    checked(spec["native_turbulence"])
    checked(spec["reference_arithmetic"])
    sys.path.insert(0, spec["mpmath_path"])
    import mpmath as mp
    from eos5_column_reference_v2 import exact, functions

    native = read(spec["opening_result"])
    assert native["native_withheld_opening_verified"] and not native["original_mixing_branch_admitted"]
    source = read(native["specification"])
    settings = read(spec["settings"])["response_settings"]
    assert settings["eq_of_state_type"] == 5 and settings["tke_mxl_choice"] == 2
    with np.load(checked(source["state"]), allow_pickle=False) as archive:
        initial = {key: archive[key] for key in ("tau", "Nsqr", "maskW", "dzt", "dzw", "zt")}
    with np.load(checked(native["opening"]), allow_pickle=False) as saved:
        actual = dict(saved)
    tau = int(initial["tau"])
    bounds = {}
    with mp.workdps(75):
        backend = SimpleNamespace(asarray=lambda x: x, maximum=max, sqrt=mp.sqrt, log=mp.log)
        density = functions(checked(spec["equation_of_state"]).read_text(), backend)["gsw_rho"]
        for i, (side, xy) in enumerate(zip(("west", "east"), ((29, 5), (30, 5)), strict=True)):
            wet = initial["maskW"][xy]
            bottom = int(np.flatnonzero(wet)[0])
            width = initial["dzt"].astype(L)
            archived = initial["Nsqr"][xy][..., tau].astype(L)
            energy = actual["turbulence"][i].astype(L)
            _, limited = native_length(energy, archived, wet, width, settings["mxl_min"])
            observed = actual["native_mixing_length"][i].astype(L)
            assert np.max(abs(limited[wet] - observed[wet])) <= (
                500 * np.finfo(float).eps * np.max(abs(observed[wet]))
            )
            recovered = np.zeros_like(archived)
            jumps = {}
            for k in range(bottom, len(energy) - 1):
                p = exact(abs(initial["zt"][k]))
                down = density(exact(actual["salt"][i, k]), exact(actual["temp"][i, k]), p)
                above = density(exact(actual["salt"][i, k + 1]), exact(actual["temp"][i, k + 1]), p)
                jump = above - down
                jumps[str(k)] = float(jump)
                N = -exact(settings["grav"]) / exact(settings["rho_0"]) * jump / exact(initial["dzw"][k])
                recovered[k] = L(str(N))
            recovered[-1] = recovered[-2]
            branch = {}
            for beta in spec["controls"]:
                perturbed = energy * np.exp(L(beta)) if i == 0 else energy
                free, limited = native_length(perturbed, recovered, wet, width, settings["mxl_min"])
                eps = 500 * np.finfo(float).eps * max(np.max(free[wet]), L(1))
                branch[beta] = dict(
                    any_native_depth_clipping=bool(np.any(wet & (free - limited > eps))),
                    surface_depth_clipping=bool(free[-1] - limited[-1] > eps),
                )
            bounds[side] = dict(
                negative_wet_interfaces=[int(k) for k, jump in jumps.items() if jump > 0],
                minimum_native_opening_N2_per_s2=float(np.min(recovered[wet])),
                maximum_inverted_density_difference_kg_per_m3=max(0.0, max(jumps.values())),
                minimum_archived_N2_per_s2=float(np.min(archived[wet])),
                conditional_native_cap=branch,
            )
    result = dict(
        verified=True,
        specification=reference(path),
        original_branch_transfers=False,
        columns=bounds,
        scope="Exact fixed-pressure density contrasts at the measured zero opening and a separate "
              "reconstruction of the native choice-2 length limiter. Signed targets vary only "
              "incoming turbulence while holding the measured opening tracers fixed. No signed "
              "withheld opening or mixing response is claimed.",
        seconds=perf_counter() - start,
    )
    with (B / f"{STEM}.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(bounds, indent=2))


if __name__ == "__main__":
    main()
