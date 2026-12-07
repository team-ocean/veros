"""Recompute the original observer difference from the recovered GM field."""

from pathlib import Path
import time

import numpy as np

from published_directional_ordinary_v1 import read, write
from published_geometry_hdf5_exact_v1 import PREFIX as RESTART, references
from published_geometry_hdf5_gm_v1 import OUTPUTS, PREFIX
from published_geometry_anchor_v1 import PAYLOAD, ROOT, sha256


LD = np.longdouble


def transport_error(fields, beta_section, error):
    current = int(fields["tau"])
    section = int(np.argmin(abs(fields["yu"] - 26)))
    lon = (fields["xt"][2:-2] + 180) % 360 - 180
    dzt = fields["dzt"].astype(LD)
    wet = fields["maskV"][2:-2, section]
    metric = fields["dxt"][2:-2, None].astype(LD) * LD(fields["cosu"][section])
    atlas = ((lon > -80) & (lon < 20))[:, None]
    flux_error = np.diff(error[2:-2, section].astype(LD), prepend=0, axis=-1) * wet * metric * atlas
    face_temp = fields["temp"][2:-2, section:section+2, :, current].astype(LD).mean(axis=1)
    aperture = fields["hfacV"][2:-2, section].astype(LD) * dzt
    upper_edge = fields["zt"].astype(LD) + dzt / 2
    fraction_below = (aperture - np.clip(upper_edge + 1000, 0, aperture)) / np.maximum(aperture, LD("1e-20"))
    return dict(atlantic_heat=float(np.sum(flux_error * face_temp) * beta_section / LD("1e15")),
                amoc_below_1000m=float(-np.sum(flux_error * fraction_below) / LD("1e6")))


def main():
    started = time.monotonic()
    names = (f"{PREFIX}-specification.json", f"{PREFIX}/native.json", f"{PREFIX}-guard.json")
    spec, raw, guard = [read(name) for name in names]
    assert raw["status"] == "measured_derived_gm_histories" and not guard.get("returncode")
    assert raw["producer_sha256"] == spec["producer_sha256"] == sha256(ROOT / "published_geometry_hdf5_gm_v1.py")
    assert raw["specification_sha256"] == sha256(ROOT / names[0])
    budget = guard["resource_budget"]
    assert budget["seconds"] <= spec["budget"]["timeout_seconds"]
    assert budget["sampled_peak_process_tree_mib"] <= spec["budget"]["process_memory_mib"]
    assert raw["new_ocean_steps"] == raw["new_ocean_products"] == 0
    assert raw["compiled_diagnostic_calls"] == spec["budget"]["maximum_diagnostic_calls"]
    prior = read(spec["observer"]["path"], spec["observer"]["sha256"])
    restore = read(f"{RESTART}-specification.json", spec["restart_spec_sha256"])
    _, _, (anchor, _, capture, _) = references(restore)
    assert sha256(PAYLOAD) == anchor["payload"]["sha256"]
    payload = ROOT / PREFIX / "diagnostics.npz"
    assert sha256(payload) == raw["payload_sha256"]
    transfer_spec = read("published-geometry-hdf5-observer-v1-specification.json", prior["specification_sha256"])
    weights = transfer_spec["observer_inputs"]
    constants = ROOT / weights["path"]
    assert sha256(constants) == weights["sha256"]
    with np.load(constants, allow_pickle=False) as data:
        physical_scale = LD(data["cp"]) * LD(data["reference_density"])

    with np.load(payload, allow_pickle=False) as guesses, np.load(PAYLOAD, allow_pickle=False) as archive:
        fields = {name: archive[f"leaf_{capture['variable_names'].index(name)}"] for name in
                  (*OUTPUTS, "tau", "taum1", "yu", "xt", "maskV", "dxt", "cosu", "dzt", "temp", "hfacV", "zt")}
        results = {}
        for label, slot in (("current", "tau"), ("previous", "taum1")):
            error = {}
            assert raw["lanes"][label]["slot"] == int(fields[slot])
            for name in OUTPUTS:
                difference = guesses[f"{label}_{name}"].astype(LD) - fields[name].astype(LD)
                magnitude = float(np.sqrt(np.sum(difference**2) / np.sum(fields[name].astype(LD)**2)))
                np.testing.assert_allclose(magnitude, raw["lanes"][label]["comparisons"][name]["relative_l2"],
                                           rtol=2e-14, atol=1e-25)
                error[name] = magnitude
            transport = transport_error(fields, physical_scale, guesses[f"{label}_B1_gm"] - fields["B1_gm"])
            fraction = {name: abs(value / prior["observations"][name]["read_minus_full"]) for name, value in transport.items()}
            passes = (max(error.values()) <= spec["relative_field_tolerance"]
                      and max(fraction.values()) <= spec["relative_observation_tolerance_against_omission"])
            results[label] = dict(relative_l2=error, physical_transport_error=transport,
                                  fraction_of_omission_error=fraction, passes=passes)
    output = ROOT / f"{PREFIX}-decision.json"
    assert not output.exists()
    sources = {name: sha256(ROOT / name) for name in (*names, str(payload.relative_to(ROOT)), spec["observer"]["path"])}
    write(output, dict(
        status="independently_verified_restart_gm_history_comparison", sources=sources,
        verifier_sha256=sha256(Path(__file__)), lanes=results,
        seconds=time.monotonic()-started, guarded_seconds=budget["seconds"], new_ocean_steps=0, new_ocean_products=0,
        scope="One HDF5 restart on the fixed published nonstable geometry path with its original saved settings.",
    ))


if __name__ == "__main__":
    main()
