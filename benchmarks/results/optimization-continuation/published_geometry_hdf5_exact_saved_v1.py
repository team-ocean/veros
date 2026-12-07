"""Cross-check the archived file and original field digests after patched restart."""

from pathlib import Path
import time

import h5py
import numpy as np

from published_directional_ordinary_v1 import read, write
from published_geometry_hdf5_exact_v1 import PREFIX, REPO, references
from published_geometry_hdf5_v1 import PAYLOAD, RESTART_PATH, ROOT, sha256


def main():
    started = time.monotonic()
    names = (f"{PREFIX}-specification.json", f"{PREFIX}/native.json", f"{PREFIX}-guard.json")
    spec, raw, guard = [read(name) for name in names]
    parent, standard, (anchor, anchor_spec, capture, (_, source, _, path)) = references(spec)
    assert raw["status"] == "verified_native_hdf5_endpoint" and not guard.get("returncode")
    assert raw["producer_sha256"] == spec["producer_sha256"] == sha256(ROOT / "published_geometry_hdf5_exact_v1.py")
    assert raw["specification_sha256"] == sha256(ROOT / names[0])
    assert raw["runtime"] == source["runtime"] and guard["base_head"] == source["published_research_head"]
    assert guard["gpu_extension_sha256"] == source["gpu_extension_sha256"]
    assert raw["new_ocean_steps"] == spec["budget"]["native_steps"] and raw["new_ocean_products"] == 0
    assert raw["original_hdf5_record_unchanged"]
    assert sha256(RESTART_PATH) == raw["hdf5_sha256"] == parent["hdf5"]["sha256"]
    assert sha256(PAYLOAD) == anchor["payload"]["sha256"]
    for name, sources in spec["production_sources"].items():
        assert sha256(REPO / name) == sources["candidate"]
    with h5py.File(RESTART_PATH, "r") as store, np.load(PAYLOAD, allow_pickle=False) as archive:
        before = archive[f"leaf_{capture['variable_names'].index('hfacT')}"]
        np.testing.assert_array_equal(np.asarray(store["core/hfacT"]), before)
    frames = {row["day"]: row["field_digests"] for row in path["boundaries"]}
    start, stop = anchor_spec["anchor_day"], anchor_spec["target_day"]
    old = standard["day10_hashes"]
    restored = raw["restored_hashes"]
    corrected = {name for name in restored if restored[name] != old[name]}
    assert corrected == set(raw["geometry"]) and len(corrected) == 8
    assert all(restored[name] == frames[start][name] for name in corrected)
    missing = {name for name in restored if restored[name] != frames[start][name]}
    assert missing == set(parent["unmarked_fields_changed_in_prefix_and_missing"])
    assert raw["final_hashes"] == frames[stop] and len(frames[stop]) == 137
    assert sum(value == frames[stop][name] for name, value in standard["day20_hashes"].items()) == 63
    resource = guard["resource_budget"]
    assert resource["seconds"] <= spec["budget"]["timeout_seconds"]
    output = ROOT / f"{PREFIX}-decision.json"
    assert not output.exists()
    sources = {name: sha256(ROOT / name) for name in names}
    write(output, dict(
        status="independently_verified_partial_cell_hdf5_restart_candidate", sources=sources,
        verifier_sha256=sha256(Path(__file__)), exact_restored_geometry=sorted(corrected),
        initial_omitted_mismatch_count=len(missing), day20_original_matching_fields=63, day20_candidate_matching_fields=137,
        hdf5_schema_changed=False, hdf5_sha256=raw["hdf5_sha256"],
        new_ocean_steps=raw["new_ocean_steps"], new_ocean_products=raw["new_ocean_products"],
        guarded_seconds=resource["seconds"], verification_seconds=time.monotonic()-started,
        scope="Standard restart reader with the patched geometry reconstruction on the original HDF5 file and published CUDA replay.",
    ))


if __name__ == "__main__":
    main()
