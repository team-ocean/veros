"""Reconstruct seed partitions and their independent mixing-column checks."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

root = Path(__file__).resolve().parent
output = root / "geometry-seed-partition-verification.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    path = Path(path)
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def verify(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]


paths = [root / name for name in ("geometry-native-seed-partition-gpu/result.json",
         "geometry-native-seed-partition-gpu-guard.json", "geometry-native-mixing-reduction-gpu/result.json",
         "geometry-native-mixing-reduction-gpu-guard.json", "geometry-numpy-history-metadata-isolated-v2-probe/result.json")]
partition, guard, reduction, reduction_guard, fd = [json.loads(path.read_text()) for path in paths]
for report in (partition, reduction, fd):
    assert report["status"] == "measured"
    verify(report["producer"])
    for parent in report["parents"]:
        verify(parent)
for report in (guard, reduction_guard):
    assert "status" not in report and "stop_reason" not in report
    assert report["resource_budget"]["available_reserve_mib"] == 1500
groups = partition["partitions"]
fields = [field for group in groups.values() for field in group]
assert len(fields) == len(set(fields)) == 124
for key in ("input_frame", "terminal_seed", "native_tangent"):
    verify(partition[key])
trials = []
full_history, sum_history = {}, {}
with np.load(partition["input_frame"]["path"]) as inputs, np.load(partition["terminal_seed"]["path"]) as seeds, np.load(partition["native_tangent"]["path"]) as tangents:
    for trial in partition["trials"]:
        verify(trial["gradient"])
        names = fields if trial["group"] == "full" else groups[trial["group"]]
        forward = float(np.sum([np.sum(tangents[name].astype(np.longdouble) * seeds["terminal_" + name].astype(np.longdouble), dtype=np.longdouble) for name in names], dtype=np.longdouble))
        with np.load(trial["gradient"]["path"]) as gradients:
            reverse = float(np.sum([np.sum(gradients[name].astype(np.longdouble) * inputs["tangent_" + name].astype(np.longdouble), dtype=np.longdouble) for name in fields], dtype=np.longdouble))
            assert np.isclose(reverse, trial["adjoint_contraction"], rtol=1e-15, atol=1e-15)
            assert np.isclose(forward, trial["jvp_contraction"], rtol=1e-15, atol=1e-15)
            histories = []
            for sample in fd["samples"]:
                for key in ("plus", "minus"):
                    verify(sample[key])
                with np.load(sample["plus"]["path"]) as plus, np.load(sample["minus"]["path"]) as minus:
                    difference = float(np.sum([np.sum((plus[name].astype(np.longdouble) - minus[name].astype(np.longdouble)) * seeds["terminal_" + name].astype(np.longdouble), dtype=np.longdouble)
                                               for name in names], dtype=np.longdouble) / (2 * sample["epsilon"]))
                derivative = float(gradients[sample["field"]][tuple(sample["index"])])
                saved = next(row for row in trial["histories"] if row["field"] == sample["field"] and row["epsilon"] == sample["epsilon"])
                assert np.isclose(saved["finite_difference"], difference, rtol=1e-15, atol=1e-15)
                assert saved["adjoint"] == derivative
                histories.append(dict(field=sample["field"], epsilon=sample["epsilon"], adjoint=derivative,
                                      finite_difference=difference, passes=bool(np.isclose(derivative, difference, rtol=1e-5, atol=1e-9))))
                if sample["epsilon"] == 1e-8:
                    if trial["group"] == "full":
                        full_history[sample["field"]] = derivative
                    else:
                        sum_history[sample["field"]] = sum_history.get(sample["field"], np.longdouble(0)) + np.longdouble(derivative)
        trials.append(dict(group=trial["group"], native_jvp=forward, native_adjoint=reverse,
                           passes=bool(np.isclose(forward, reverse, rtol=1e-5, atol=1e-9)), histories=histories))
assert len(trials) == 9
assert {row["group"] for row in trials if not row["passes"]} == {"full", "tracers", "density", "stability", "eke"}
for field in full_history:
    assert np.isclose(full_history[field], sum_history[field], rtol=1e-13, atol=1e-12)
verify(reduction["input_arrays"])
with np.load(reduction["input_arrays"]["path"]) as arrays:
    for sample in reduction["samples"]:
        x, y, z, _ = sample["index"]
        column = (x - 2, y - 2)
        matrices = []
        for offset in (0, 3):
            a, b, c = [arrays[f"coefficient_{index}"][column] for index in range(offset, offset + 3)]
            matrices.append(np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1))
        seed = arrays["temperature_seed" if sample["field"] == "dtemp" else "salinity_seed"][column]
        derivative = float(-51840 * np.linalg.solve(matrices[0].T, np.linalg.solve(matrices[1].T, seed))[z])
        assert derivative == sample["dense_transpose"] == sample["reduced_native_adjoint"]
        assert all(np.isclose(derivative, value, rtol=1e-5, atol=1e-9) for value in sample["independent_differences"])
        assert not np.isclose(derivative, sample["full_native_adjoint"], rtol=1e-5, atol=1e-9)
result = dict(status="passed", producer=ref(__file__), parents=[ref(path) for path in paths], trials=trials,
              history_partition_additivity=True, original_full_gradient_bitwise=partition["trials"][0]["original_gradient_bitwise"],
              reported_reverse_cache_size=partition["reverse_signatures"],
              single_executable_identity_verified=False, mixing_reduction=reduction["samples"],
              new_ocean_steps=0, completed_case=False, seconds=time.perf_counter() - started,
              scope="Multiple full-state seed groups fail, including direct tracer outputs. The independent two-stage mixing column transpose matches the saved ordinary differences and the reduced GPU reverse, while excluding the full-graph history gradients. This narrows the execution context but does not identify a unique primitive or compiler transformation. The partition producer reports a zero JIT cache size, so one executable identity is not established by that counter.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: result[key] for key in ("status", "history_partition_additivity", "seconds")}))
