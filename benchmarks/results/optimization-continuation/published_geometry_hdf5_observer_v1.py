"""Measure the day-10 observation error of the verified HDF5 restore."""

from decimal import Decimal as D, localcontext
import hashlib
from pathlib import Path
import time

import h5py
import numpy as np

from published_directional_ordinary_v1 import read, write
from published_geometry_hdf5_exact_v1 import PREFIX as RESTART, references
from published_geometry_hdf5_v1 import RESTART_PATH
from published_geometry_anchor_v1 import PAYLOAD, ROOT, sha256
from published_inverse_switch_transfer_saved_v1 import observer


PREFIX = "published-geometry-hdf5-observer-v1"
LD = np.longdouble


def array_sha256(value):
    return hashlib.sha256(np.ascontiguousarray(value)).hexdigest()


def observations(spec, raw, capture, frame, transfer_name):
    declared = ("area_t", "hfacT", "hfacV", "maskV", "dzt", "dxt", "zt", "cosu")
    dependencies = (*declared, "temp", "salt", "v", "B1_gm", "tau", "xt", "yt", "yu")
    indexed = {name: index for index, name in enumerate(capture["variable_names"])}
    with np.load(PAYLOAD, allow_pickle=False) as archive:
        fields = {name: archive[f"leaf_{indexed[name]}"] for name in dependencies}
    for name in dependencies:
        digest = array_sha256(fields[name])
        assert digest == frame["field_digests"][name]
        if name != "B1_gm":
            assert digest == raw["restored_hashes"][name]
    assert raw["restored_hashes"]["itt"] == frame["field_digests"]["itt"]
    assert sha256(RESTART_PATH) == raw["hdf5_sha256"]
    with h5py.File(RESTART_PATH, "r") as store:
        assert "B1_gm" not in store["core"]
        for name in ("temp", "salt", "v", "hfacT", "tau"):
            np.testing.assert_array_equal(store["core"][name][()], fields[name])
    zero = np.zeros_like(fields["B1_gm"])
    assert array_sha256(zero) == raw["restored_hashes"]["B1_gm"]

    lon = (fields["xt"][2:-2] + 180) % 360 - 180
    lat = fields["yt"][2:-2]
    atlantic = (lon > -80) & (lon < 20)
    section = int(np.argmin(abs(fields["yu"] - 26)))
    north = atlantic[:, None] & ((lat > 15) & (lat < 65))[None, :]
    with np.load(ROOT / transfer_name, allow_pickle=False) as saved:
        constants = {name: saved[name] for name in ("cp", "reference_density", "scales")}
        for name in declared:
            np.testing.assert_array_equal(fields[name], saved[name])
        np.testing.assert_array_equal(atlantic, saved["atlantic"])
        np.testing.assert_array_equal(north, saved["north"])
        assert section == int(saved["section"])
    data = dict(**{name: fields[name] for name in declared}, **constants,
                north=north, atlantic=atlantic, section=section)
    tau = int(fields["tau"])
    for key, stream in (("saved", fields["B1_gm"]), ("restored", zero)):
        for name in ("temp", "salt"):
            data[f"{key}_10_{name}"] = fields[name][2:-2, 2:-2, :, tau]
        data[f"{key}_10_v"] = fields["v"][2:-2, section, :, tau]
        data[f"{key}_10_b1"] = stream[2:-2, section]
    native = observer(data, "saved", 10)
    readback = observer(data, "restored", 10)
    expected = np.asarray(frame["reference_observations"], dtype=LD)
    np.testing.assert_allclose(native, expected, rtol=spec["observation_rtol"], atol=spec["observation_atol"])
    np.testing.assert_array_equal(native[:-2], readback[:-2])

    stream = fields["B1_gm"][2:-2, section].astype(LD)
    v_width = fields["dxt"][2:-2, None].astype(LD) * LD(fields["cosu"][section])
    gm_flux = np.diff(stream, axis=-1, prepend=0) * v_width * fields["maskV"][2:-2, section] * atlantic[:, None]
    temp = fields["temp"][2:-2, :, :, tau].astype(LD)
    thickness = fields["dzt"].astype(LD)
    aperture = fields["hfacV"][2:-2, section].astype(LD) * thickness
    edge = fields["zt"].astype(LD) + thickness / 2
    below = aperture - np.clip(edge + 1000, 0, aperture)
    gm_heat = LD(constants["cp"]) * LD(constants["reference_density"]) * np.sum(
        gm_flux * (temp[:, section] + temp[:, section + 1]) / 2
    )
    gm_amoc = -np.sum(gm_flux * below / np.maximum(aperture, LD("1e-20")))
    physical_scales = constants["scales"][-2:]
    np.testing.assert_allclose(-(readback[-2:] - native[-2:]) * physical_scales,
                               [gm_heat, gm_amoc], rtol=2e-14, atol=1e-12)
    return native, readback, physical_scales, [float(gm_heat), float(gm_amoc)]


def loss(archived, affected, restored):
    with localcontext() as ctx:
        ctx.prec = 48

        def trajectory(label):
            frames = archived["paths"][label]["boundaries"]
            assert [frame["day"] for frame in frames] == [10, 20, 30]
            return tuple(D(value) for frame in frames for value in frame["reference_observations"])

        target = trajectory("truth")
        control = trajectory("base")
        original = trajectory(affected)
        rates = tuple(max(abs(a - y), D("0.001")) for a, y in zip(control, target, strict=True))
        replacement = tuple(D(str(value)) for value in restored[-2:])
        changed = original[:30] + replacement + original[32:]
        assert len(changed) == len(original) == 96

        def evaluate(vector):
            return sum(((a - y) / rate)**2 for a, y, rate in zip(vector, target, rates, strict=True)) / len(vector)

        return dict(original=float(evaluate(original)), with_readback_day10=float(evaluate(changed)),
                    increase=float(evaluate(changed) - evaluate(original)),
                    uncertainty_units=[float((b - a) / scale) for a, b, scale in
                                       zip(original[30:32], replacement, rates[30:32], strict=True)])


def main():
    started = time.monotonic()
    spec_name = f"{PREFIX}-specification.json"
    spec = read(spec_name)
    assert sha256(Path(__file__)) == spec["producer_sha256"]
    decision = read(spec["restart"]["path"], spec["restart"]["sha256"])
    restart_spec_name = f"{RESTART}-specification.json"
    restart_spec = read(restart_spec_name, decision["sources"][restart_spec_name])
    native_name = f"{RESTART}/native.json"
    raw = read(native_name, decision["sources"][native_name])
    _, _, (anchor, anchor_spec, capture, (_, _, archived, path)) = references(restart_spec)
    assert sha256(PAYLOAD) == anchor["payload"]["sha256"]
    assert decision["day20_candidate_matching_fields"] == 137
    assert path is archived["paths"][spec["affected_path"]]
    assert anchor_spec["anchor_day"] == path["boundaries"][0]["day"] == 10
    transfer_name = spec["observer_inputs"]["path"]
    assert sha256(ROOT / transfer_name) == spec["observer_inputs"]["sha256"]
    native, restored, scales, gm = observations(spec, raw, capture, path["boundaries"][0], transfer_name)
    outcome = loss(archived, spec["affected_path"], restored)
    result = dict(
        status="verified_immediate_hdf5_observation_difference", unaffected_profile_observations=30,
        observations={
            label: dict(full_carry=float(a * scale / unit), hdf5_read=float(b * scale / unit),
                        read_minus_full=float((b - a) * scale / unit), omitted_gm=float(g / unit), units=units)
            for label, a, b, scale, g, unit, units in zip(
                ("atlantic_heat", "amoc_below_1000m"), native[-2:], restored[-2:], scales, gm,
                (1e15, 1e6), ("PW", "Sv"), strict=True,
            )
        },
        single_path_original_loss_diagnostic=outcome, day20_full_carry_match_preserved=True,
        changes_original_inference_gate=False, new_ocean_steps=0, new_ocean_products=0,
        seconds=time.monotonic()-started, specification_sha256=sha256(ROOT / spec_name),
        producer_sha256=sha256(Path(__file__)),
    )
    output = ROOT / f"{PREFIX}-decision.json"
    assert not output.exists()
    write(output, result)


if __name__ == "__main__":
    main()
