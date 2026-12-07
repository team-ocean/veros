"""Reproduce the bounded allocation with an independent extended-precision root."""

from decimal import localcontext
import hashlib
import json
from pathlib import Path

import numpy as np

from published_directional_ordinary_v1 import read
from published_directional_v1 import ROOT, sha256
from published_inverse_bounded_allocation_v1 import PREFIX, fixed_evidence
from published_inverse_ordinary_v1 import fixed_inputs
from published_inverse_tke_source_saved_v1 import reconstruct


LD = np.longdouble


def oracle(available, volume, power, dt):
    sign = np.sign(power)
    target = abs(power)
    positive = np.maximum(0, available[..., :-1])
    interior = volume[..., :-1]
    surface = volume[..., -1].sum()
    assert surface > 0
    lower, upper = LD(0), target / surface

    def allocation_at(rate):
        return rate * positive / (positive + dt * rate)

    for _ in range(100):
        trial = (lower + upper) / 2
        if trial == lower or trial == upper:
            break
        allocated = trial * surface + (allocation_at(trial) * interior).sum()
        if allocated > target:
            upper = trial
        else:
            lower = trial
    rate = (lower + upper) / 2
    work = np.empty_like(available)
    work[..., :-1] = allocation_at(rate) * sign
    work[..., -1] = rate * sign
    return work


def layer_and_band_fractions(work, volume, power, latitude):
    integral = work * volume / power
    bands = ((-90, -60), (-60, -30), (-30, 0), (0, 30), (30, 60), (60, 90))
    return dict(surface=float(integral[..., -1].sum()), interior=float(integral[..., :-1].sum()),
                by_native_level=integral.sum(axis=(0, 1)).astype(float).tolist(),
                surface_by_latitude_band={f"{lo}:{hi}": float(integral[:, (latitude >= lo) & (latitude < hi), -1].sum())
                                          for lo, hi in bands})


def main(output):
    names = (f"{PREFIX}-specification.json", f"{PREFIX}/result.json", f"{PREFIX}-guard.json")
    spec, raw, guard = [read(name) for name in names]
    regular, layer, archived, _, _, closure, captured, native, prior = fixed_evidence(spec)
    source, _, _ = fixed_inputs(regular)
    assert raw["status"] == "verified_frozen_allocation_capture" and "returncode" not in guard
    assert raw["runtime"] == source["runtime"] and guard["public_head"] == source["published_research_head"]
    assert guard["gpu_extension_sha256"] == source["gpu_extension_sha256"]
    assert sha256(ROOT / "published_inverse_bounded_allocation_v1.py") == raw["producer_sha256"] == spec["producer_sha256"]
    assert raw["new_ocean_steps"] == spec["budget"]["native_steps"] and raw["new_ocean_products"] == 0
    assert raw["isolated_allocation_calls"] == spec["budget"]["isolated_allocation_calls"]
    assert raw["target"] == captured["target"]
    assert raw["paths"].keys() == native["paths"].keys()
    frame = layer["source_frame"]
    assert sha256(Path(frame["path"])) == frame["sha256"]
    with np.load(frame["path"], allow_pickle=False) as history:
        latitude = history["value_yt"]
    digest = hashlib.sha256(np.ascontiguousarray(latitude)).hexdigest()
    assert all(item["boundaries"][0]["field_digests"]["yt"] == digest for item in archived["paths"].values())
    latitude = latitude[2:-2]
    native_level = raw["level"]
    cell = raw["target"]["owned_x"], raw["target"]["owned_y"]
    energy_allowance = LD(spec["power_machine_epsilon_allowance"] * np.finfo(np.float64).eps)
    reports = {}
    for label, item in raw["paths"].items():
        assert item["day"] == 17 and item["replay_day"] == 10
        input_archive = item["array"]
        path = ROOT / input_archive["path"]
        assert sha256(path) == input_archive["sha256"]
        with np.load(path, allow_pickle=False) as data:
            arrays = {name: data[name].astype(LD) for name in ("prior", "area", "dzw", "zt", "depth", "legacy", "bounded")}
            wet = data["mask_w"].astype(bool)
        old, area, nominal, zt, depth, legacy, bounded = (
            arrays[name] for name in ("prior", "area", "dzw", "zt", "depth", "legacy", "bounded")
        )
        nominal[-1] /= 2
        volume = np.where(wet, area[..., None] * nominal, 0)
        occupied = np.maximum(0, 1 - np.maximum(0, (-depth[..., None] - zt) / nominal))
        available = np.where(wet, old * occupied, 0)
        power = LD(item["power"])
        assert power < 0
        dt = LD(raw["dt"])
        assert abs((legacy * volume).sum() - power) <= energy_allowance * abs(power)
        expected = oracle(available, volume, power, dt)
        np.testing.assert_allclose(bounded, expected, rtol=spec["rate_rtol"], atol=spec["rate_atol"])
        native_error = abs((bounded * volume).sum() - power) / abs(power)
        oracle_error = abs((expected * volume).sum() - power) / abs(power)
        assert max(native_error, oracle_error) <= energy_allowance
        interior = wet[..., :-1]
        accounts = np.maximum(0, available[..., :-1])
        assert np.all(dt * np.abs(expected[..., :-1][interior]) <= accounts[interior] * (1 + energy_allowance))
        signed = native["paths"][label]["captures"]["17"]
        np.testing.assert_array_equal(old[cell], signed["input_tke"])
        np.testing.assert_array_equal(legacy[cell], signed["P_diss_adv"])
        with localcontext() as context:
            context.prec = 65
            start, profile, *_ = reconstruct(dict(signed, P_diss_adv=expected[cell].astype(float).tolist()), native["settings"])
        positive_stock = (np.maximum(old, 0) * occupied * volume).sum()
        deficit = (np.maximum(-old, 0) * occupied * volume).sum()
        assert positive_stock > 0
        reports[label] = dict(
            legacy=layer_and_band_fractions(legacy, volume, power, latitude),
            bounded=layer_and_band_fractions(expected, volume, power, latitude),
            absolute_redistributed_fraction=float((volume * abs(legacy - expected)).sum() / (2 * abs(power))),
            native_relative_conservation_error=float(native_error), oracle_relative_conservation_error=float(oracle_error),
            max_native_oracle_rate_error=float(np.max(abs(bounded - expected))),
            legacy_focal_rate=float(legacy[cell + (native_level,)]), bounded_focal_rate=float(expected[cell + (native_level,)]),
            negative_interior_old_tke_volume_fraction=float(volume[..., :-1][old[..., :-1] < 0].sum() / volume[..., :-1].sum()),
            occupied_tke_deficit_over_positive_stock=float(deficit / positive_stock),
            frozen_column_focal_tke_j_per_kg=float(profile[native_level - start]),
        )
    threshold = closure["day18_tke_threshold_at_fixed_other_inputs"]
    result = dict(status="verified_domain_bounded_allocation",
                  paths=reports, focal_threshold_j_per_kg=threshold,
                  all_frozen_columns_below_focal_activation=all(row["frozen_column_focal_tke_j_per_kg"] < threshold
                                                                for row in reports.values()),
                  native_steps=raw["new_ocean_steps"], native_products=0, isolated_allocation_calls=raw["isolated_allocation_calls"],
                  guarded_seconds=guard["resource_budget"]["seconds"], verifier_sha256=sha256(Path(__file__)),
                  sources={name: sha256(ROOT / name) for name in (*names, spec["primary"])},
                  allocation_source_sha256=prior["allocation_source_sha256"])
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["status"], result["all_frozen_columns_below_focal_activation"])
    for label, row in reports.items():
        print(label, row["legacy"]["surface"], row["bounded"]["surface"], row["absolute_redistributed_fraction"],
              row["native_relative_conservation_error"], row["frozen_column_focal_tke_j_per_kg"])


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
