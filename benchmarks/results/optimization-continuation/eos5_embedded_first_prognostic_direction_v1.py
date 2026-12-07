"""Assemble the independent prognostic directions for the next native opening."""

import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-first-prognostic-direction-v1"
L = np.longdouble
EPS = np.finfo(float).eps
CELLS = ((29, 5), (30, 5))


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


def arrays(item):
    with np.load(checked(item), allow_pickle=False) as saved:
        return dict(saved)


def advective_velocity(u, v, geometry):
    area_x = geometry["cost"][None, 1:, None] * geometry["dxt"][1:, None, None]
    area_y = (geometry["cost"] * geometry["dyt"])[None, 1:, None]
    cosu = geometry["cosu"][None, :, None]
    divergence = (u[1:, 1:] - u[:-1, 1:]) / area_x
    divergence += (cosu[:, 1:] * v[1:, 1:] - cosu[:, :-1] * v[1:, :-1]) / area_y
    w = np.zeros_like(u)
    w[1:, 1:] = -np.cumsum(divergence * geometry["maskW"][1:, 1:] * geometry["dzt"], axis=-1)
    return w


def projected_faces(velocities, geometry, settings, *, verify_balance=True):
    directions = {axis: np.zeros_like(geometry["maskW"], dtype=L) for axis in ("u", "v")}
    depth_residual = {}
    for key, derivative in velocities.items():
        axis, x, y = key.split("-")
        x, y = int(x), int(y)
        wet = geometry[f"mask{axis.upper()}"][x, y]
        depth = geometry["dzt"][wet]
        mean = np.dot(depth, derivative)
        scale = np.dot(depth, abs(derivative))
        if verify_balance:
            assert abs(mean) <= 500 * EPS * scale, key
        depth_residual[key] = float(abs(mean) / scale) if scale else 0.0
        # The original closed vertical friction conserves depth-integrated
        # transport, so it supplies no first-step barotropic forcing.
        directions[axis][x, y, wet] = derivative - mean / depth.sum()
    for value in directions.values():
        if settings["enable_cyclic_x"]:
            value[-2:] = value[2:4]
            value[:2] = value[-4:-2]
    directions["w"] = advective_velocity(directions["u"], directions["v"], geometry)
    return directions, depth_residual


def main():
    begin = perf_counter()
    spec_path = B / f"{STEM}-specification.json"
    spec = json.loads(spec_path.read_text())
    assert spec["producer"] == reference(__file__)
    for item in spec["native_sources"]:
        checked(item)
    exterior = load(spec["exterior"])
    accepted = load(spec["first_mixing"])
    assert exterior["first_exterior_turbulence_direction_verified"]
    assert accepted["first_embedded_mixing_tangent_accepted"]
    signed = load(spec["signed_work"])
    geometry_keys = ("maskW", "maskU", "maskV", "area_t", "cost", "cosu", "dxt", "dyt", "dzt", "dzw")
    raw, face_sets = {}, {}
    geometry = {}
    for beta, item in spec["native_runs"].items():
        live = load(item)
        assert live["first_common_native_correction_verified"] and live["status"] == "verified"
        with np.load(checked(live["completed_state"]), allow_pickle=False) as state:
            current = int(state["tau"])
            prior = int(state["taum1"])
            if beta == "0":
                geometry = {key: state[key] if key.startswith("mask") else state[key].astype(L)
                            for key in geometry_keys}
                turbulence_prior = state["tke"][..., prior]
            fields = {key: state[key][..., current].astype(L) for key in ("u", "v", "w", "tke", "eke", "temp", "salt")}
            for key in ("eke", "temp", "salt"):
                fields[key] += state[f"{key}_low"][..., current].astype(L)
            raw[beta] = fields
        pair = load(signed["work_pair_results"][beta]["first"])
        assert pair["status"] == "verified"
        face_sets[beta] = arrays(pair["momentum_output"])
    settings = load(spec["native_settings"])["response_settings"]
    assert not settings["enable_partial_cells"] and settings["enable_streamfunction"]
    mixing = arrays(accepted["first_corrected_direction"])
    ordered_faces = list(face_sets["0"])
    velocity, balanced = projected_faces(
        {key: mixing[f"velocity_{i}"].astype(L) for i, key in enumerate(ordered_faces)}, geometry, settings
    )
    turbulence = arrays(exterior["rotated_turbulence_direction"])
    transport = arrays(spec["explicit_transport"])
    shape = geometry["maskW"].shape
    predicted = dict(
        **velocity,
        tke=turbulence["first_rotated_turbulence_direction"].astype(L),
        tke_previous=np.zeros(shape, dtype=L),
        dtke_previous=transport["first_turbulence_tendency_direction"],
    )
    for key in ("temp", "salt", "eke"):
        predicted[key] = np.zeros(shape, dtype=L)
    saved = dict()
    for name in ("temp", "salt"):
        saved[f"{name}_high"] = np.zeros(shape, dtype=float)
        saved[f"{name}_low"] = np.zeros(shape, dtype=float)
    for i, (x, y) in enumerate(CELLS):
        side = ("west", "east")[i]
        wet = geometry["maskW"][x, y]
        predicted["eke"][x, y, wet] = mixing[f"{side}_eddy_energy"]
        for j, name in enumerate(("temp", "salt")):
            for part in ("high", "low"):
                saved[f"{name}_{part}"][x, y, wet] = mixing[f"{side}_{part}"][j]
            predicted[name][x, y, wet] = (
                saved[f"{name}_high"][x, y, wet].astype(L) + saved[f"{name}_low"][x, y, wet].astype(L)
            )
    wet = geometry["maskW"][29, 5]
    predicted["tke_previous"][29, 5, wet] = turbulence_prior[29, 5, wet]
    widths = geometry["dzw"].copy()
    widths[-1] /= 2
    weights = L(settings["rho_0"]) * geometry["area_t"][..., None] * widths * geometry["maskW"]
    summaries = {}
    for radius in ("0.001", "0.0003"):
        h = L(radius)
        larger = raw[radius]
        smaller = raw["-" + radius]
        actual = {key: (larger[key] - smaller[key]) / 2 for key in raw["0"]}
        # Compare like finite samples to separate numerical projection error
        # from the truncation error of comparing a slope to a finite change.
        observed_faces = {key: (face_sets[radius][key].astype(L) - face_sets["-" + radius][key].astype(L)) / 2
                          for key in ordered_faces}
        trial, _ = projected_faces(observed_faces, geometry, settings, verify_balance=False)
        velocity_errors = {}
        for axis in ("u", "v"):
            scale = max(np.max(abs(larger[axis])), np.max(abs(smaller[axis])))
            difference = np.max(abs(actual[axis] - trial[axis]))
            assert difference <= 500 * EPS * scale, axis
            velocity_errors[axis] = float(difference)
        continuity = advective_velocity(actual["u"], actual["v"], geometry)
        w_error = np.max(abs(actual["w"][1:, 1:] - continuity[1:, 1:]))
        scale = max(np.max(abs(larger["w"])), np.max(abs(smaller["w"])))
        assert w_error <= 500 * EPS * scale

        energy_fields = {}
        for name in ("tke", "eke"):
            error = np.sum(weights * abs(actual[name] - h * predicted[name]), axis=-1)
            effect = np.sum(weights * abs(actual[name]), axis=-1)
            assert np.all(error <= L(".01") + L(".002") * effect), name
            energy_fields[name] = float(np.max(error))
        tracer_error = {}
        for name in ("temp", "salt"):
            error = np.max(abs(actual[name] - h * predicted[name]))
            scale = np.max(abs(actual[name]))
            roundoff = 500 * EPS * np.max(abs(raw["0"][name]))
            assert error <= roundoff + L(".002") * scale, name
            tracer_error[name] = float(error)
        summaries[radius] = dict(
            momentum_roundoff=velocity_errors, continuity_roundoff=float(w_error),
            energy_direction_error_J=energy_fields, tracer_direction_errors=tracer_error,
        )

    path = B / f"{STEM}-directions.npz"
    result = dict(
        verified=True,
        first_prognostic_seed_verified=True,
        actual_second_opening_derivative_verified=False,
        two_step_mixing_tangent_accepted=False,
        specification=reference(spec_path),
        relative_face_depth_balance=balanced,
        observations=summaries,
        peak_memory_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        seconds=perf_counter() - begin,
        scope="Independent prognostic and turbulence-history directions assembled on the original "
              "rotated grid. Equation-of-state diagnostics and the second opening still require "
              "derivatives. The barotropic comparison bounds differences from measured first "
              "rotated velocities at the existing binary64 roundoff scale.",
    )
    assert result["peak_memory_mib"] <= spec["budget"]["process_memory_mib"]
    with path.open("xb") as stream:
        np.savez_compressed(stream, **{key: value.astype(float) for key, value in predicted.items()}, **saved)
    result["directions"] = reference(path)
    with (B / f"{STEM}.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
