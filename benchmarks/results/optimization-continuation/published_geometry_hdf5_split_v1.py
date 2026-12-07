"""Separate sources of differences in a standard HDF5 geometry restart."""

import hashlib
from pathlib import Path
import platform
import sys
import time

from published_directional_ordinary_v1 import read, write
from published_geometry_hdf5_v1 import PAYLOAD, RESTART_PATH, ROOT, inputs as hdf5_inputs, sha256


PREFIX = "published-geometry-hdf5-split-v1"


def inputs(spec):
    parent = read(spec["parent"], spec["parent_sha256"])
    assert parent["status"] == "verified_hdf5_checkpoint_comparison" and parent["outcome"] == "hdf5_endpoint_differs"
    original = "published-geometry-hdf5-v1-specification.json"
    hdf5_spec = read(original, parent["sources"][original])
    raw_name = "published-geometry-hdf5-v1/result.json"
    return parent, read(raw_name, parent["sources"][raw_name]), hdf5_inputs(hdf5_spec)


def main(output):
    from benchmarks.ad_demos.baseline import configure

    configure("gpu")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from benchmarks.ad_demos.responses import Response
    from veros import restart
    from veros.core.special import tdma_

    started = time.monotonic()
    spec_name = f"{PREFIX}-specification.json"
    spec = read(spec_name)
    parent, standard, (anchor, anchor_spec, capture, (regular, source, raw, path)) = inputs(spec)
    runtime = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__, platform="cuda")
    assert runtime == source["runtime"] and jax.default_backend() == "gpu" and tdma_.HAS_GPU_EXT
    assert sha256(PAYLOAD) == anchor["payload"]["sha256"] and sha256(RESTART_PATH) == parent["hdf5"]["sha256"]
    report = dict(status="running", new_ocean_steps=0, runtime=runtime, lanes={})
    write(output, report)
    ocean = ResearchOcean(dict(raw["config"], artifact_directory=str(output.parent)), CASES[regular["case"]])
    prepared = ocean.prepared
    response = Response(ocean, regular["control_indices"], ocean.config)
    initial, parameters = ocean.controls(response.full(jnp.asarray(path["controls"], dtype=jnp.float64)))
    assert {name: float(value) for name, value in parameters.items()} == capture["parameters"]
    leaves, structure = jax.tree.flatten(initial)
    assert list(initial.variables.fields()) == capture["variable_names"]
    assert [[list(leaf.shape), np.dtype(leaf.dtype).str] for leaf in leaves] == capture["schema"]
    with np.load(PAYLOAD, allow_pickle=False) as archive:
        arrays = [archive[f"leaf_{i}"] for i in range(len(leaves))]
        assert [[list(array.shape), array.dtype.str] for array in arrays] == capture["schema"]
        checkpoint = jax.tree.unflatten(structure, [jax.device_put(value) for value in arrays])

    def field_hashes(carry):
        return {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest() for name, value in carry.variables.items()}

    expected = {frame["day"]: frame["field_digests"] for frame in path["boundaries"]}
    anchor_day, target_day = anchor_spec["anchor_day"], anchor_spec["target_day"]
    assert field_hashes(checkpoint) == expected[anchor_day]
    prepared.check_status(checkpoint)
    state = ocean.sim.state
    prepared.install(initial, state)
    with state.settings.unlock():
        original_filename = state.settings.restart_input_filename
        state.settings.restart_input_filename = str(RESTART_PATH)
    try:
        restart.read_restart(state)
    finally:
        with state.settings.unlock():
            state.settings.restart_input_filename = original_filename
    hdf5 = prepared.pack(state)
    assert field_hashes(hdf5) == standard["day10_hashes"]
    geometry = sorted(parent["anchor_mismatches_in_written_fields"] + parent["additional_unmarked_fields_differing_after_read"])
    omitted = parent["unmarked_fields_changed_in_prefix_and_missing"]
    assert set(geometry) == {"hfacT", "hfacU", "hfacV", "ht", "hu", "hur", "hv", "hvr"}
    assert len(omitted) == 50 and sorted(geometry + omitted) == parent["hdf5_anchor_mismatches"]
    variants = [
        ("reference", checkpoint, []),
        ("standard_hdf5", hdf5, []),
        ("restore_geometry", prepared.replace_variables(hdf5, **{k: checkpoint.variables.get(k) for k in geometry}), geometry),
        ("restore_omitted_fields", prepared.replace_variables(hdf5, **{k: checkpoint.variables.get(k) for k in omitted}), omitted),
    ]
    report["blocks"] = dict(geometry=geometry, omitted_fields=omitted)
    span = target_day - anchor_day
    assert span * len(variants) == spec["budget"]["native_steps"]
    reference = None
    obs = jax.jit(ocean.observe)
    quantities = dict(temp="maskT", salt="maskT", tke="maskW", u="maskU", v="maskV", w="maskW", psi="maskT")
    for label, carry, replaced in variants:
        before = field_hashes(carry)
        if replaced:
            assert all(before[name] == (expected[anchor_day][name] if name in replaced else standard["day10_hashes"][name])
                       for name in before)
        report["lanes"][label] = row = dict(day10_matches=sum(value == expected[anchor_day][name] for name, value in before.items()))
        write(output, report)
        final = carry
        for _ in range(span):
            final, _ = prepared.step(final, parameters=parameters)
            report["new_ocean_steps"] += 1
            if int(final.failure_code):
                break
        row["failure_code"] = int(final.failure_code)
        if row["failure_code"]:
            row["failed_iteration"] = int(final.failed_iteration)
            write(output, report)
            continue
        assert int(final.variables.itt) == target_day
        hashes = field_hashes(final)
        row["day20_mismatches"] = sorted(name for name, value in hashes.items() if value != expected[target_day][name])
        row["day20_matches"] = len(hashes) - len(row["day20_mismatches"])
        if label == "reference":
            assert hashes == expected[target_day]
            reference = final
        if label == "standard_hdf5":
            assert hashes == standard["day20_hashes"]
        assert reference is not None
        owned = (slice(2, -2), slice(2, -2))
        measures = {}
        tau = int(final.variables.tau)
        assert tau == int(reference.variables.tau)
        for field, mask_name in quantities.items():
            before_mask = np.asarray(reference.variables.get(mask_name)[owned], dtype=bool)
            after_mask = np.asarray(final.variables.get(mask_name)[owned], dtype=bool)
            np.testing.assert_array_equal(before_mask, after_mask)
            if field == "psi":
                before_mask = before_mask[..., -1]
            actual = np.asarray(final.variables.get(field)[owned + (Ellipsis, tau)])[before_mask]
            expected_values = np.asarray(reference.variables.get(field)[owned + (Ellipsis, tau)])[before_mask]
            assert np.isfinite(actual).all() and np.isfinite(expected_values).all()
            delta = actual.astype(np.longdouble) - expected_values
            measures[field] = dict(max_absolute=float(np.max(abs(delta))), rms=float(np.sqrt(np.mean(delta**2))))
        row.update(physical_fields=measures, normalized_observation_max_absolute=float(np.max(abs(np.asarray(
            obs(final) - obs(reference))))))
        write(output, report)
    report.update(status="completed_split_replay", producer_sha256=sha256(Path(__file__)),
                  specification_sha256=sha256(ROOT / spec_name), seconds=time.monotonic()-started)
    write(output, report)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
