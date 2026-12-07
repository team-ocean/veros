"""Measure the effect of reading a remapped carry on mismatched level widths."""

from pathlib import Path
import tempfile
import time

import h5py
import numpy as np

from published_directional_ordinary_v1 import read, write
from published_geometry_anchor_v1 import ROOT, sha256


PREFIX = "vertical-grid-hdf5-reference-v1"


def inventory(carry, name):
    vs = carry.variables
    interior = np.s_[2:-2, 2:-2]
    LD = np.longdouble
    area = np.asarray(vs.area_t[interior], dtype=LD)
    width = np.asarray(vs.dzt, dtype=LD)
    fraction = np.asarray(vs.hfacT[interior], dtype=LD)
    volume = area[..., None] * width * fraction
    tracer = np.asarray(vs.get(name)[interior], dtype=LD)
    return np.sum(volume[..., None] * tracer, axis=(0, 1, 2))


def main():
    from benchmarks.ad_demos.baseline import configure

    configure("cpu")
    import jax.numpy as jnp
    from bathymetry_helpers import BathymetryBasin
    from veros import restart, runtime_settings
    from veros.io_tools import hdf5 as h5tools

    began = time.monotonic()
    spec_name = f"{PREFIX}-specification.json"
    spec = read(spec_name)
    basin = BathymetryBasin()
    prepared, original = basin.prepared, basin.initial
    widths = jnp.asarray(spec["candidate_widths_m"], dtype=original.variables.dzt.dtype)
    candidate = prepared.with_vertical_grid(original, widths=widths)
    prepared.check_status(candidate)
    np.testing.assert_array_equal(candidate.variables.kbot, original.variables.kbot)
    np.testing.assert_array_equal(candidate.variables.maskT, original.variables.maskT)
    np.testing.assert_array_equal(candidate.variables.dzt, widths)
    assert float(widths.sum()) == float(original.variables.dzt.sum())
    variables = ("temp", "salt")
    wanted = {name: inventory(candidate, name) for name in variables}
    for name in variables:
        np.testing.assert_allclose(wanted[name], inventory(original, name),
                                   rtol=spec["inventory_relative_tolerance"], atol=0)

    settings = basin.sim.state.settings
    with tempfile.TemporaryDirectory(prefix="veros-grid-readback-") as directory:
        path = str(Path(directory) / "restart.h5")
        prepared.install(candidate)
        with settings.unlock():
            settings.restart_input_filename = settings.restart_output_filename = path
        object.__setattr__(runtime_settings, "diskless_mode", False)
        try:
            restart.write_restart(basin.sim.state, force=True)
            h5tools._wait_for_disk(path)
        finally:
            object.__setattr__(runtime_settings, "diskless_mode", True)
        with h5py.File(path, "r") as file:
            recorded_widths = [name for name in ("dzt", "dzw") if name in file["core"]]
        snapshots = {}
        for label, destination in (("matching", candidate), ("original_widths", original)):
            prepared.install(destination)
            restart.read_restart(basin.sim.state)
            restored = prepared.pack(basin.sim.state)
            for name in variables:
                np.testing.assert_array_equal(restored.variables.get(name), candidate.variables.get(name))
            np.testing.assert_array_equal(restored.variables.dzt, destination.variables.dzt)
            snapshots[label] = dict(
                reconstructed_widths_m=np.asarray(restored.variables.dzt).tolist(),
                inventory_relative_error_by_slot={
                    name: np.asarray((inventory(restored, name) - wanted[name]) / wanted[name], dtype=float).tolist()
                    for name in variables
                },
            )
    correct = snapshots["matching"]["inventory_relative_error_by_slot"]
    incorrect = snapshots["original_widths"]["inventory_relative_error_by_slot"]
    assert max(abs(value) for values in correct.values() for value in values) <= spec["inventory_relative_tolerance"]
    assert min(abs(value) for value in incorrect["temp"]) > spec["inventory_relative_tolerance"]
    assert not recorded_widths
    output = ROOT / f"{PREFIX}-decision.json"
    assert not output.exists()
    sources = {}
    for name in ("veros/remapping.py", "veros/restart.py", "veros/core/geometry.py", "test/bathymetry_helpers.py"):
        sources[name] = sha256(ROOT.parents[2] / name)
    write(output, dict(
        status="verified_silent_hdf5_vertical_grid_mismatch", restored_tracer_histories_exact=True,
        grid_metric_datasets_in_core=recorded_widths, reads=snapshots, source_sha256=sources,
        new_ocean_steps=0, new_ocean_products=0, seconds=time.monotonic()-began,
        specification_sha256=sha256(ROOT / spec_name), producer_sha256=sha256(Path(__file__)),
    ))


if __name__ == "__main__":
    main()
