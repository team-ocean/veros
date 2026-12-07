"""Differentiate the native first-step Superbee turbulence transport."""

import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-first-turbulence-transport-v1"
L = np.longdouble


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


def maximum(a, da, b, db):
    return np.maximum(a, b), np.where(a > b, da, np.where(a < b, db, np.maximum(da, db)))


def minimum(a, da, b, db):
    value, slope = maximum(-a, -da, -b, -db)
    return -value, -slope


def superbee(slope_ratio, direction):
    nonnegative, slope = maximum(slope_ratio, direction, 0, 0)
    a, da = minimum(2 * nonnegative, 2 * slope, 1, 0)
    b, db = minimum(nonnegative, slope, 2, 0)
    return maximum(a, da, b, db)


def fluxes(field, direction, geometry, dt):
    mask = geometry["maskW"]
    for axis, velocity in enumerate((geometry["u_wgrid"], geometry["v_wgrid"], geometry["w_wgrid"])):
        slices = [slice(2, -2), slice(2, -2), slice(None)]
        mask_slices = [slice(None)] * 3
        low, high = mask_slices.copy(), mask_slices.copy()
        low[axis], high[axis] = slice(0, -1), slice(1, None)
        connected = np.zeros_like(mask)
        connected[tuple(low)] = mask[tuple(low)] & mask[tuple(high)]
        if axis == 0:
            dx = geometry["cost"][None, 2:-2, None] * geometry["dxt"][1:-2, None, None]
        elif axis == 1:
            dx = (geometry["cost"] * geometry["dyt"])[None, 1:-2, None]
        else:
            dx = geometry["dzw"][None, None, :-1]
            velocity, scalar, tangent, connected = (
                np.pad(array, ((0, 0), (0, 0), (1, 1)), mode="edge")
                for array in (velocity, field, direction, connected)
            )
        if axis != 2:
            scalar, tangent = field, direction
        stencils = []
        for offset in range(-1, 3):
            stencil = slices.copy()
            stencil[axis] = slice(1 + offset, -2 + offset or None)
            stencils.append(tuple(stencil))
        a, b, c, d = stencils
        r0 = (scalar[c] - scalar[b]) * connected[b]
        r1 = np.where(velocity[b] > 0, (scalar[b] - scalar[a]) * connected[a],
                      (scalar[d] - scalar[c]) * connected[c])
        d0 = (tangent[c] - tangent[b]) * connected[b]
        d1 = np.where(velocity[b] > 0, (tangent[b] - tangent[a]) * connected[a],
                      (tangent[d] - tangent[c]) * connected[c])
        threshold = L("1e-20")
        assert not np.any((abs(r0) == threshold) & (d0 != 0) & (velocity[b] != 0))
        small = abs(r0) < threshold
        denominator = np.where(small, threshold, r0)
        ratio = r1 / denominator
        dratio = (d1 - ratio * np.where(small, 0, d0)) / denominator
        limiter, dlimiter = superbee(ratio, dratio)
        speed = velocity[b]
        if axis == 1:
            speed = speed * geometry["cosu"][None, 1:-2, None]
        courant = abs(speed * dt / dx)
        scale = 1 + (courant - 1) * limiter
        f = np.zeros_like(field)
        derivative = np.zeros_like(field)
        target = b if axis != 2 else (slice(2, -2), slice(2, -2), slice(None, -1))
        f[target] = (speed * (scalar[b] + scalar[c]) - abs(speed) * scale * r0) / 2
        derivative[target] = (
            speed * (tangent[b] + tangent[c])
            - abs(speed) * (scale * d0 + (courant - 1) * dlimiter * r0)
        ) / 2
        yield f, derivative


def divergence(flux, geometry, width):
    east, north, top = flux
    area_y = geometry["cost"][None, 2:-2, None]
    lateral = (
        (east[1:-3, 2:-2, :] - east[2:-2, 2:-2, :]) / (area_y * geometry["dxt"][2:-2, None, None])
        + (north[2:-2, 1:-3, :] - north[2:-2, 2:-2, :]) / (area_y * geometry["dyt"][None, 2:-2, None])
    )
    tendency = -np.diff(top, axis=-1, prepend=0) / width
    tendency[2:-2, 2:-2, :] += lateral * geometry["maskW"][2:-2, 2:-2, :]
    return tendency


def main():
    begin = perf_counter()
    spec_path = B / f"{STEM}-specification.json"
    spec = json.loads(spec_path.read_text())
    assert spec["producer"] == reference(__file__)
    for item in spec["native_sources"]:
        checked(item)
    audit = load(spec["rotation_audit"])
    assert audit["verified"] and not audit["native_direction_accepted"]
    settings = load(spec["native_settings"])["response_settings"]
    assert settings["enable_tke_superbee_advection"] and not settings["enable_tke_upwind_advection"]
    assert not settings["enable_partial_cells"]
    dt = L(settings["dt_tracer"])
    adams_bashforth_factor = dt * (L("1.5") + L(settings["AB_eps"]))
    velocities = ("u_wgrid", "v_wgrid", "w_wgrid")
    static = (*velocities, "maskW", "cost", "cosu", "dxt", "dyt", "dzw", "area_t")
    observed, olds, earlier_tendency = {}, {}, {}
    geometry = {}
    for beta, item in spec["native_runs"].items():
        live = load(item)
        assert live["status"] == "verified" and live["first_common_native_correction_verified"]
        with np.load(checked(live["completed_state"]), allow_pickle=False) as archive:
            current_index = int(archive["taum1"])
            untouched_index = int(archive["taup1"])
            if beta == "0":
                geometry = {key: archive[key] if key == "maskW" else archive[key].astype(L) for key in static}
            assert all(np.array_equal(archive[key], geometry[key]) for key in static)
            observed[beta] = archive["dtke"][..., current_index].astype(L)
            earlier_tendency[beta] = archive["dtke"][..., untouched_index]
            olds[beta] = archive["tke"][..., current_index].astype(L)
    assert all(np.array_equal(prior, earlier_tendency["0"]) for prior in earlier_tendency.values())
    base = olds["0"]
    initial_direction = np.zeros_like(base)
    controlled = (29, 5, geometry["maskW"][29, 5])
    initial_direction[controlled] = base[controlled]
    width = geometry["dzw"].copy()
    width[-1] /= 2
    weight = L(settings["rho_0"]) * geometry["area_t"][..., None] * width
    volume_mask = geometry["maskW"].copy()
    volume_mask[:2] = volume_mask[-2:] = False
    volume_mask[:, :2] = volume_mask[:, -2:] = False
    weight = weight * volume_mask
    primal, tangent = zip(*fluxes(base, initial_direction, geometry, dt), strict=True)
    _, left_tangent = zip(*fluxes(base, -initial_direction, geometry, dt), strict=True)
    baseline = divergence(primal, geometry, width)
    tendency_direction = divergence(tangent, geometry, width)
    left = -divergence(left_tangent, geometry, width)

    def maximum_column_work(value):
        return np.max(np.sum(weight * abs(value), axis=-1)) * adams_bashforth_factor

    base_error = maximum_column_work(baseline - observed["0"])
    assert base_error <= L(".01"), str(base_error)
    one_sided_change = L(".001") * maximum_column_work(tendency_direction - left)
    assert one_sided_change <= L(".01"), str(one_sided_change)
    checks = {}
    for h in ("0.001", "0.0003"):
        high, low = (observed[key] for key in (h, "-" + h))
        finite = (high - low) / (2 * L(h))
        error = maximum_column_work(finite - tendency_direction)
        maximum_work = maximum_column_work(finite)
        assert error <= L(".002") * maximum_work, (h, str(error))
        checks[h] = dict(relative_column_work_error=float(error / maximum_work),
                         affected_wet_cells=int(np.count_nonzero(tendency_direction * volume_mask)))

    directions_path = B / f"{STEM}-direction.npz"
    with directions_path.open("xb") as stream:
        np.savez_compressed(
            stream,
            first_turbulence_transport_direction=np.asarray(adams_bashforth_factor * tendency_direction, dtype=float),
            first_turbulence_tendency_direction=np.asarray(tendency_direction, dtype=float),
        )
    result = dict(
        verified=True,
        first_native_turbulence_transport_direction_verified=True,
        two_step_mixing_tangent_accepted=False,
        specification=reference(spec_path),
        directions=reference(directions_path),
        baseline_work_error_J=float(base_error),
        largest_original_scale_one_sided_work_difference_J=float(one_sided_change),
        comparisons=checks,
        scope="The independent first-step explicit turbulent-energy transport derivative uses the "
              "original fixed W-grid velocities and signed initial perturbations only for validation.",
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
