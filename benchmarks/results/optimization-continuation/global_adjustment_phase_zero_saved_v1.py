"""Independently verify the original prepared global map's reconstruction."""

from pathlib import Path
import re
import time
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from global_adjustment_phase_zero_v2 import PREFIX, ROOT, references
from published_directional_ordinary_v1 import read, write
from published_geometry_anchor_v1 import sha256


LD = np.longdouble
INNER = np.s_[2:-2, 2:-2]


def water_components(data):
    wet = data["maskT"][INNER][..., -1].astype(bool)
    index = np.full(wet.shape, -1, dtype=int)
    index[wet] = np.arange(np.count_nonzero(wet))
    rows, cols = [], []
    for i, j in np.argwhere(wet):
        x, y = i + 2, j + 2
        for neighbor, height in ((((i + 1) % wet.shape[0], j), data["hu"][x, y]),
                                 ((i, j + 1), data["hv"][x, y])):
            if height > 0:
                assert neighbor[1] < wet.shape[1] and wet[neighbor]
                rows.append(index[i, j])
                cols.append(index[neighbor])
    graph = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(wet.sum(), wet.sum())).tocsr()
    count, labels = connected_components(graph, directed=False)
    return wet, count, labels


def verify_histories(data, archive, fields):
    wet, count, labels = water_components(data)
    weights = data["area_t"][INNER][wet].astype(LD)
    ref = data["reference_psi"][INNER][wet, 0].astype(LD)
    offset = 0
    outcomes = {}
    tke = None
    for field in fields:
        name, size, scale = (field[key] for key in ("field", "coordinates", "scale"))
        actual = data[f"constructed_{name}"]
        interior = actual[INNER]
        mask = data[f"mask_{name}"]
        assert mask.ndim == field["mask_dims"] and interior.size == size
        slots = np.s_[offset:offset + size]
        width = (None,) * (actual.ndim - mask.ndim)
        active = np.broadcast_to(mask[INNER][(...,) + width], interior.shape).astype(bool)
        raw = archive["state"][slots].reshape(interior.shape) * scale
        expected = np.where(active, raw, 0)
        if name == "psi":
            adjusted = expected[wet].astype(LD)
            for region in range(count):
                cells = labels == region
                area = weights[cells]
                target = np.sum(ref[cells] * area) / area.sum()
                mean = np.sum(adjusted[cells] * area[:, None], axis=0) / area.sum()
                adjusted[cells] += target - mean
            expected[wet] = adjusted
        else:
            np.testing.assert_array_equal(actual[:2], actual[-4:-2])
            np.testing.assert_array_equal(actual[-2:], actual[2:4])
        np.testing.assert_allclose(interior, expected, rtol=8e-15, atol=8e-16 if name != "psi" else 1e-11)
        assert not np.any(interior[~active])
        outcomes[name] = dict(
            coordinates=size, active_coordinates=int(active.sum()), inactive_coordinates=int((~active).sum()),
            maximum_absolute_error=float(abs(interior - expected).max()),
        )
        if name == "tke":
            mapped = archive["value"][slots].reshape(interior.shape) * scale
            slot_names = ("current", "previous", "next")
            tke = {}
            for source, values in (("prepared", raw), ("constructed", interior), ("mapped", mapped)):
                tke[source] = {}
                for idx, label in enumerate(slot_names):
                    wet_values = values[..., idx][active[..., idx]]
                    tke[source][label] = dict(
                        negative=int(np.count_nonzero(wet_values < 0)),
                        minimum=float(wet_values.min()),
                    )
            assert tke["prepared"] == tke["constructed"]
            assert tke["constructed"]["current"]["negative"] and tke["mapped"]["current"]["negative"]
        offset += size
    assert offset == archive["state"].size and tke is not None
    return dict(fields=outcomes, pressure_connected_components=count, tke=tke)


def density_oracle(snapshot, data, settings):
    with ZipFile(snapshot) as sources:
        eos = sources.read("veros/core/density/gsw.py").decode()
    values = [LD(value) for value in re.findall(r"^v\d{2} = ([0-9.e+\-]+)$", eos, re.M)]
    assert len(values) == 48
    salt, temp = (data[f"constructed_{name}"].astype(LD) for name in ("salt", "temp"))
    sqrt_s = np.sqrt(salt)
    pressure = abs(data["zt"]).astype(LD)[None, None, :, None]

    def calculate(s, t, root_s, p):
        # Evaluate the physical density and subtract the reference in extended precision.
        ts = t * t
        ps = p * p
        numer = (1, t, ts, ts * t, s, s * t, s * ts, s * root_s, s * root_s * t,
                 s * root_s * ts, s * root_s * ts * t, p, p * t, p * ts, p * s,
                 p * s * t, ps, ps * t, ps * ts, ps * s)
        denom = (1, t, ts, ts * t, ts * ts, s, s * t, s * ts, s * ts * t, s * ts * ts,
                 s * root_s, s * root_s * t, s * root_s * ts, s * root_s * ts * t,
                 s * root_s * ts * ts, s * s, p, p * t, p * ts, p * ts * t, p * s, p * s * t,
                 ps, ps * t, ps * ts, ps * t * s, ps * p, ps * p * t)
        return sum(c * x for c, x in zip(values[:20], numer, strict=True)) / sum(
            c * x for c, x in zip(values[20:], denom, strict=True)
        ) - LD(str(settings["rho_0"]))

    reconstructed = calculate(salt, temp, sqrt_s, pressure) * data["maskT"][..., None]
    upper_density = calculate(salt[:, :, 1:], temp[:, :, 1:], sqrt_s[:, :, 1:], pressure[:, :, :-1])
    buoyancy = -(upper_density - reconstructed[:, :, :-1]) * LD(str(settings["grav"]))
    buoyancy *= data["maskW"][:, :, :-1, None] / (LD(str(settings["rho_0"])) * data["dzw"][None, None, :-1, None])
    buoyancy = np.concatenate((buoyancy, buoyancy[:, :, -1:]), axis=2)
    comparisons = dict(rho=(reconstructed, 3e-12), Nsqr=(buoyancy, 2e-14))
    for name, (value, tol) in comparisons.items():
        np.testing.assert_allclose(data[name], value, atol=tol, rtol=0)
    assert np.isfinite(data["int_drhodT"]).all() and np.isfinite(data["int_drhodS"]).all()
    assert np.isfinite(data["Hd"]).all() and not np.any(data["Hd"][~data["maskT"].astype(bool)])
    return dict(
        maximum_absolute_reconstruction_error={name: float(abs(data[name] - value).max())
                                               for name, (value, _) in comparisons.items()},
        maximum_change_from_stored_inputs={name: float(abs(data[name] - data[f"reference_{name}"]).max())
                                           for name in comparisons},
    )


def main(output):
    started = time.monotonic()
    names = (f"{PREFIX}-specification.json", f"{PREFIX}/native.json", f"{PREFIX}-guard.json")
    spec, raw, guard = [read(name) for name in names]
    parent, snapshot, restart = references(spec)
    span_name = "prepared-linear-span-v1.json"
    span = read(span_name, "13764d46f36d5833649f165e92e746d7842cad6d566ea4751ce6115541ae0978")
    assert raw["status"] == "reproduced_original_phase_zero_mapping"
    budget = guard["resource_budget"]
    assert raw["seconds"] < budget["timeout_seconds"] == spec["budget"]["timeout_seconds"]
    assert budget["sampled_peak_process_tree_mib"] <= spec["budget"]["memory_mib"]
    assert guard.get("stop_reason") in (None, "timeout")
    assert raw["specification_sha256"] == sha256(ROOT / names[0])
    assert raw["producer_sha256"] == spec["producer_sha256"] == sha256(ROOT / "global_adjustment_phase_zero_v2.py")
    assert guard["snapshot_sha256"] == sha256(snapshot)
    assert guard["verified_source_files"] == len(parent["provenance"]["source_sha256"])
    assert guard["native_extensions"] == parent["provenance"]["native_extensions"]
    assert raw["new_ocean_steps"] == spec["budget"]["maximum_ocean_steps"] and raw["new_ocean_products"] == 0
    path = ROOT / PREFIX / "phase-zero.npz"
    assert sha256(path) == raw["payload_sha256"]
    assert path.stat().st_mtime_ns <= (ROOT / names[1]).stat().st_mtime_ns < (ROOT / names[2]).stat().st_mtime_ns
    with np.load(path, allow_pickle=False) as data, np.load(restart, allow_pickle=False) as archive:
        packed = {key: archive[key] for key in ("state", "value")}
        np.testing.assert_array_equal(data["packed_replay"], packed["value"])
        assert abs(packed["value"] - packed["state"]).max() == raw["root_residual"]
        history = verify_histories(data, packed, raw["archive_fields"])
        density = density_oracle(snapshot, data, raw["settings"])
        tke_scale = next(row["scale"] for row in raw["archive_fields"] if row["field"] == "tke")
        current_minimum = history["tke"]["prepared"]["current"]["minimum"]
        required_norm = -current_minimum / tke_scale
        eligible_norm = span["combined_direction_norm"]
        assert required_norm > max(eligible_norm, *span["original_direction_norms"])
        forcing = {}
        convention_difference = {}
        with ZipFile(snapshot) as sources:
            interpolation = sources.read("veros/tools/setup.py").decode()
        assert "current_time = current_time % cycle_length" in interpolation
        for direction in ("x", "y"):
            records = data[f"tau{direction}"]
            predicted = records[..., 0].copy()
            variable = "du" if direction == "x" else "dv"
            wet_surface = data[f"mask_{variable}"][INNER][..., -1].astype(bool)
            if direction == "x":
                predicted += (data["research_wind_mean"] + data["research_wind_seasonal"]) * data["mask_du"][..., -1]
            actual = data[f"surface_tau{direction}"]
            np.testing.assert_allclose(actual, predicted, atol=2e-16, rtol=0)
            forcing[direction] = float(abs(predicted - actual).max())
            shifted = (records[..., -1] - records[..., 0]) / 2
            convention_difference[direction] = float(
                np.linalg.norm(shifted[INNER][wet_surface]) / np.linalg.norm(actual[INNER][wet_surface])
            )
    sources = {name: sha256(ROOT / name) for name in (*names, f"{PREFIX}/phase-zero.npz", spec["parent"], span_name)}
    interrupted = spec["interrupted_attempt"]
    assert sha256(ROOT / interrupted["log"]) == interrupted["log_sha256"]
    assert not output.exists()
    write(output, dict(
        status="independently_verified_phase_zero_global_adjustment_reference", **history, density=density,
        phase_zero_forcing_maximum_errors=forcing, fields_bitwise_in_packed_replay=len(raw["archive_fields"]),
        midpoint_forcing_convention_relative_difference=convention_difference,
        root_residual=raw["root_residual"], original_root_threshold=parent["root_acceptance_threshold"],
        current_tke_scaled_correction_norm_lower_bound=required_norm, verified_span_candidate_norm=eligible_norm,
        guarded_seconds=budget["seconds"], verification_seconds=time.monotonic() - started,
        guard_returncode=guard.get("returncode", 0), guard_stop_reason=guard.get("stop_reason"),
        sources=sources, verifier_sha256=sha256(Path(__file__)), new_ocean_steps=1, new_ocean_products=0,
        interrupted_attempt=interrupted,
        scope="One ordinary phase-zero mapping on the original prepared state and source snapshot. No new transpose or physical, root or implicit-admission result.",
    ))


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
