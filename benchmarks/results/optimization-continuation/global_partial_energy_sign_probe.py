"""Locate active negative energies in matched partial/full-cell global runs."""

from pathlib import Path
import hashlib
import time

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from veros.core.geometry import wgrid_thickness

root = Path(__file__).parent
directory = root / "global-partial-energy-sign"
assert not directory.exists()
directory.mkdir()
output = directory / "products.json"
config = dict(setup="global_4deg", physics="default", mode="study", steps=13,
              spinup_steps=0, neutral_policy="default", ram_checkpoints=4, disk_checkpoints=0, device="cpu")
started = time.perf_counter()
report = dict(status="running", config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              provenance=collect(config, source_directory=directory / "sources"), measurements=[], first_negative={}, snapshots=[],
              scope="Matched native global geometry forward runs with midpoint partial cells and the full-cell limit of the same surface-pressure configuration. Compare current wet energies for 13 days. This is a sign/conditioning diagnostic, not a positivity remedy or a geometry matrix acceptance run.")


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
ocean = ResearchOcean(config, CASES["geometry_trajectory"])
initial = ocean.initial
full = ocean.prepared.with_bathymetry(initial, ocean.prepared.bathymetry_bounds(initial)[1])
cases = {"midpoint_partial_cells": initial, "full_cell_limit": full}


def summary(carry):
    vs = carry.variables
    wet = np.asarray(vs.maskW[2:-2, 2:-2]).astype(bool)
    width = np.asarray(wgrid_thickness(ocean.prepared._make_state(vs))[2:-2, 2:-2])
    volume = width * np.asarray(vs.area_t[2:-2, 2:-2, None])
    fields = {}
    for name in ("tke", "eke"):
        values = np.asarray(getattr(vs, name)[2:-2, 2:-2, :, vs.tau])
        assert np.all(np.isfinite(values[wet]))
        physical = values[wet]
        negative = np.sum(volume * np.maximum(-values, 0))
        positive = np.sum(volume * np.maximum(values, 0))
        location = np.unravel_index(np.argmin(np.where(wet, values, np.inf)), values.shape)
        fields[name] = dict(minimum=float(physical.min()), maximum=float(physical.max()),
                            negative_cells=int(np.sum(physical < 0)), below_minus_1e12_cells=int(np.sum(physical < -1e-12)),
                            wet_cells=int(np.sum(wet)), minimum_interior_index=list(map(int, location)),
                            occupied_inventory=float(np.sum(volume * values)),
                            negative_to_positive_inventory_ratio=float(negative / max(positive, 1e-300)))
    return fields


report["initial"] = {label: summary(carry) for label, carry in cases.items()}
save()
for day in range(1, 14):
    for label, old in list(cases.items()):
        current = ocean.prepared.step(old)[0]
        ocean.prepared.check_status(current)
        fields = summary(current)
        for name in ("tke", "eke"):
            key = label + ":" + name
            if fields[name]["below_minus_1e12_cells"] and key not in report["first_negative"]:
                report["first_negative"][key] = dict(day=day, **fields[name])
                for sign, carry in (("before", old), ("after", current)):
                    path = directory / f"{label}-{name}-day-{day}-{sign}.npz"
                    np.savez_compressed(path, **{n:np.asarray(v) for n,v in carry.variables.items()},
                                        failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
                    report["snapshots"].append(dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        cases[label] = current
        report["measurements"].append(dict(day=day, case=label, fields=fields))
        save()
report["status"] = "measured"
save()
print(dict(status=report["status"], seconds=report["seconds"], first_negative=report["first_negative"], final=report["measurements"][-2:]))
