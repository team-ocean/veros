"""Form a physical initialization oracle for along-passage refinement."""

from pathlib import Path
import time

import numpy as np

from passage_transport_attribution_v1 import LD, ROOT, arrays, digest, load
from published_directional_ordinary_v1 import read, write


PREFIX = "passage-anisotropic-initial-saved-v1"


def oracle(spec):
    dx, dy, dz = (LD(str(spec[name])) for name in ("dx_m", "dy_m", "dz_m"))
    length, width, full = (LD(str(x)) for x in spec["domain_m"])
    vertices = [np.arange(int(end / step) + 1, dtype=LD) * step for end, step in ((length, dx), (width, dy))]
    x, y = [(edge[:-1] + edge[1:]) / 2 for edge in vertices]
    ridge_min, ridge_max = np.asarray(spec["ridge_m"], dtype=LD)
    gap_min, gap_max = np.asarray(spec["gap_m"], dtype=LD)
    assert all(value in vertices[0] for value in (ridge_min, ridge_max))
    assert all(value in vertices[1] for value in (gap_min, gap_max))
    ridge = (x >= ridge_min) & (x < ridge_max)
    gap = (y >= gap_min) & (y < gap_max)
    depth = np.where(ridge[:, None], np.where(gap[None, :], LD(spec["opening_depth_m"]), 0), full)
    assert np.all(depth % dz == 0)
    top = np.arange(1, int(full / dz) + 1, dtype=LD) * dz - full
    bottom = top - dz
    wet = bottom >= -depth[..., None]

    nodes, weights = [value.astype(LD) for value in np.polynomial.legendre.leggauss(4)]
    front_left, front_right = np.asarray(spec["front_m"], dtype=LD)
    assert front_left in vertices[0] and front_right in vertices[0]
    t = np.clip((x[:, None] + nodes * dx / 2 - front_left) / (front_right - front_left), 0, 1)
    anomaly = ((6 * t**5 - 15 * t**4 + 10 * t**3 - LD("0.5")) * weights).sum(axis=-1) / 2
    gradient = LD(str(spec["vertical_gradient_k_per_m"]))
    intercept = LD(10) + anomaly[:, None, None]
    temp = np.broadcast_to(intercept + gradient * (top + bottom) / 2, wet.shape) * wet
    salt = 35 * wet
    theta0 = LD("9.85")
    beta = LD("0.000167")
    rho = -LD(1024) * beta * (temp - theta0) * wet
    # Analytic integral of a linear density profile, averaged over the face.
    mean_z = (top + bottom) / 2
    mean_square = (top * top + top * bottom + bottom * bottom) / 3
    pressure = LD("9.81") * beta * ((intercept - theta0) * mean_z + gradient * mean_square / 2) * wet
    du = -(pressure[1:] - pressure[:-1]) / dx * (wet[1:] & wet[:-1])
    dv = -(pressure[:, 1:] - pressure[:, :-1]) / dy * (wet[:, 1:] & wet[:, :-1])
    return dict(xt=x, yt=y, hfacT=wet.astype(LD), temp=temp, salt=salt, rho=rho, p_hydro=pressure, du=du, dv=dv)


def main():
    began = time.monotonic()
    spec_name = f"{PREFIX}-specification.json"
    spec = read(spec_name)
    assert digest(Path(__file__)) == spec["producer_sha256"]
    study = load(spec["anisotropic_stencils"])
    assert study["status"] == "verified_saved_passage_anisotropic_stencils"
    assert study["outcomes"]["normal_only"]["endpoint_passes"] and not study["outcomes"]["transverse_only"]["endpoint_passes"]
    parent = load(load(load(spec["identity"])["static_order_evidence"])["parent"])
    row = parent["runs"][1]
    result = oracle(spec)
    errors = {}
    with arrays(row["initial"]) as initial, arrays(row["prescribed_initial_pressure"]) as pressure:
        tau = int(initial["tau"])
        for name in ("temp", "salt", "rho", "hfacT", "p_hydro", "du"):
            source = (initial if name in initial and name not in ("p_hydro", "du") else pressure)[name][2:-2, 2:-2]
            if source.ndim == 4:
                source = source[..., tau]
            np.testing.assert_array_equal(source[:, ::2], source[:, 1::2])
            reference = source[:, ::2]
            if name == "du":
                reference = reference[:-1]
            np.testing.assert_allclose(result[name], reference, rtol=0, atol=spec["maximum_absolute_errors"][name])
            errors[name] = float(abs(result[name] - reference).max())
        assert not np.any(pressure["dv"]) and not np.any(result["dv"])
        np.testing.assert_array_equal(result["xt"], initial["xt"][2:-2])
        y = initial["yt"][2:-2]
        np.testing.assert_array_equal(result["yt"], (y[::2] + y[1::2]) / 2)
        for name in ("u", "v", "w"):
            assert not np.any(initial[name])
    dx, dy, dz = [LD(spec[name]) for name in ("dx_m", "dy_m", "dz_m")]
    volume = result["hfacT"] * dx * dy * dz
    inventories = {name: float(np.sum(result[name] * volume)) for name in ("temp", "salt")}
    for row in parent["runs"]:
        np.testing.assert_allclose(list(inventories.values()), row["initial_inventory"], rtol=4e-15, atol=0)
    folder = ROOT / PREFIX
    folder.mkdir()
    payload = folder / "initial-oracle.npz"
    with payload.open("xb") as stream:
        np.savez_compressed(stream, **result)
    assert payload.stat().st_size <= spec["maximum_payload_bytes"]
    output = ROOT / f"{PREFIX}-decision.json"
    assert not output.exists()
    write(output, dict(
        status="verified_along_passage_initialization_oracle", dimensions=list(result["hfacT"].shape),
        archived_fine_y_pair_equality=True, maximum_absolute_errors=errors, tracer_inventories=inventories,
        shared_opening_area_m2=spec["opening_depth_m"] * (spec["gap_m"][1] - spec["gap_m"][0]),
        zero_meridional_pressure_force=True, new_ocean_steps=0, new_ocean_products=0, seconds=time.monotonic()-began,
        specification_sha256=digest(ROOT / spec_name), producer_sha256=digest(Path(__file__)), payload_sha256=digest(payload),
    ))


if __name__ == "__main__":
    main()
