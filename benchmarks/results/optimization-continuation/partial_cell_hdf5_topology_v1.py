"""Measure the accepted HDF5 state when one partial-cell wet index differs."""

from pathlib import Path
import tempfile
import time

import h5py
import numpy as np

from published_directional_ordinary_v1 import write
from published_geometry_anchor_v1 import ROOT, sha256


PREFIX = "partial-cell-hdf5-topology-v1"


def main():
    from benchmarks.ad_demos.baseline import configure

    configure("cpu")
    from bathymetry_helpers import make_simulation
    from veros import restart, runtime_settings
    from veros.io_tools import hdf5 as h5tools

    began = time.monotonic()
    indices = np.ones((8, 10), dtype=int)
    indices[2, 4] = 2
    source = make_simulation(bottom_indices=indices, wind=0.0).state
    destination = make_simulation(wind=0.0).state
    np.testing.assert_array_equal(source.variables.dzt, destination.variables.dzt)
    interior = np.s_[2:-2, 2:-2]
    wet = np.asarray(destination.variables.maskT)[interior]
    source_wet = np.asarray(source.variables.maskT)[interior]
    with tempfile.TemporaryDirectory(prefix="veros-wet-restart-") as directory:
        path = str(Path(directory) / "restart.h5")
        with source.settings.unlock():
            source.settings.restart_input_filename = source.settings.restart_output_filename = path
        with destination.settings.unlock():
            destination.settings.restart_input_filename = path
        object.__setattr__(runtime_settings, "diskless_mode", False)
        try:
            restart.write_restart(source, force=True)
            h5tools._wait_for_disk(path)
        finally:
            object.__setattr__(runtime_settings, "diskless_mode", True)
        with h5py.File(path) as file:
            fraction = file["core/hfacT"][()]
            assert "kbot" not in file["core"]
            np.testing.assert_array_equal(file.attrs["veros_reference_dzt"], source.variables.dzt)
        np.testing.assert_array_equal(fraction[interior] > 0, source_wet)
        np.testing.assert_array_equal(np.argwhere((fraction[interior] > 0) != wet), [[2, 4, 0]])
        restart.read_restart(source)
        np.testing.assert_array_equal(source.variables.hfacT, fraction)
        restart.read_restart(destination)
        np.testing.assert_array_equal(destination.variables.hfacT, fraction)
    actual = np.asarray(destination.variables.hfacT)[interior]
    invalid = np.argwhere(wet & (actual == 0))
    np.testing.assert_array_equal(invalid, [[2, 4, 0]])
    output = ROOT / f"{PREFIX}-decision.json"
    assert not output.exists()
    sources = {}
    for filename in ("veros/restart.py", "veros/core/geometry.py", "test/bathymetry_helpers.py"):
        sources[filename] = sha256(ROOT.parents[2] / filename)
    write(output, dict(
        status="verified_silent_hdf5_wet_index_mismatch", matched_read=True, mismatched_read_accepted=True,
        declared_wet_zero_thickness_cells=invalid.tolist(), vertical_widths_equal=True,
        saved_positive_fractions_match_source_wet_mask=True, new_ocean_steps=0, new_ocean_products=0,
        seconds=time.monotonic()-began, source_sha256=sources, producer_sha256=sha256(Path(__file__)),
        specification_sha256=sha256(ROOT / f"{PREFIX}-specification.json"),
    ))


if __name__ == "__main__":
    main()
