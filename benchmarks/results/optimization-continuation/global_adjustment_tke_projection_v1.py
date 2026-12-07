"""Replay the same phase-zero step after projecting only packed TKE to zero."""

import json
from pathlib import Path
import sys

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-tke-projection-v1"


def project(parent, state, report):
    record = next(item for item in parent["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json")
    fields = json.loads(checked(record).read_text())["fields"]
    prefix = 0
    for field in fields:
        end = prefix + field["coordinates"]
        if field["field"] == "tke":
            break
        prefix = end
    native = state[prefix:end]
    assert field["field"] == "tke" and native.size == 162000
    projected = state.copy()
    projected[prefix:end] = np.maximum(0, native)
    assert np.array_equal(native > 0, projected[prefix:end] > 0)
    assert np.array_equal(np.maximum(0, native), projected[prefix:end])
    assert np.all(projected[prefix:end] >= 0)
    report["input_projection"] = dict(negative_coordinates_replaced=int(np.count_nonzero(native < 0)),
        correction_linf=float(np.max(np.abs(projected - state))), extent=[prefix, end])
    return projected


def mapped_payload(directory, expected, mapped, parent, spec, report):
    record = next(item for item in parent["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json")
    fields = json.loads(checked(record).read_text())["fields"]
    changed = {}
    prefix = 0
    for field in fields:
        end = prefix + field["coordinates"]
        old, fresh = expected[prefix:end], mapped[prefix:end]
        if old.tobytes() != fresh.tobytes():
            changed[field["field"]] = float(np.max(np.abs(old - fresh)))
        prefix = end
    assert prefix == mapped.size == expected.size
    report["changed_packed_map_fields"] = changed
    path = directory / "projected-map.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, value=mapped)
    assert path.stat().st_size <= spec["maximum_packed_map_bytes"]
    report["projected_map"] = ref(path)


def main():
    spec_path = ROOT / (PREFIX + "-specification.json")
    spec = json.loads(spec_path.read_text())
    checked(spec["producer"])
    checked(spec["column_decision"])
    source = checked(spec["observer_worker"])
    text = source.read_text()
    changes = (
        ('PREFIX = "global-adjustment-tke-column-v1"', 'PREFIX = "global-adjustment-tke-projection-v1"'),
        ("        constructed, _ = native.construct(state, inputs)",
         "        state = project(parent, state, report)\n        constructed, _ = native.construct(state, inputs)"),
        ('np.testing.assert_array_equal(np.asarray(constructed.variables.tke), prior["constructed_tke"])',
         'np.testing.assert_array_equal(np.asarray(constructed.variables.tke), np.maximum(0, prior["constructed_tke"]))'),
        ('        assert report["packed_map_bitwise"]',
         '''        mapped_payload(output.parent, expected, mapped, parent, spec, report)
        assert not report["packed_map_bitwise"]
        assert set(report["changed_packed_map_fields"]) == {"tke", "dtke"}'''),
    )
    for before, after in changes:
        assert text.count(before) == 1, before
        text = text.replace(before, after)
    destination = ROOT / (PREFIX + "-worker-variant.py")
    if len(sys.argv) == 1:
        with destination.open("x") as stream:
            stream.write(text)
    else:
        assert destination.read_text() == text
    namespace = {"__file__": __file__, "__name__": "_projected_tke_worker", "project": project, "mapped_payload": mapped_payload}
    exec(compile(text, str(destination), "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()
