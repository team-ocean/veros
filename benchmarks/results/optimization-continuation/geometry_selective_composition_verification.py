"""Reconstruct the selective-reverse native thirty-day transpose products."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

root = Path(__file__).resolve().parent
output = root / "geometry-selective-composition-verification.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    path = Path(path)
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def verify(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]


names = ("geometry-inverse-selective-backend-opt0-composition-gpu/result.json",
         "geometry-inverse-selective-backend-opt0-composition-gpu-guard.json",
         "geometry-inverse-transpose-localization-gpu/result.json",
         "geometry-trajectory-deterministic-gpu-serial-compile/result.json",
         "geometry-history-probe-verification.json", "geometry-selective-composition-experiment.json")
new, guard, old, original, metadata, spec = [json.loads((root / name).read_text()) for name in names]
assert new["status"] == old["status"] == "measured"
assert original["status"] == "error"
for item in (new["producer"], new["parent"], new["metadata_source_compatibility"], new["execution_proof"], spec["producer"]):
    verify(item)
assert new["producer"] == spec["producer"] | dict(path=str(Path(spec["producer"]["path"]).resolve()))
budget = guard["resource_budget"]
assert "status" not in guard and "stop_reason" not in guard
for key in ("timeout_seconds", "process_memory_mib", "available_reserve_mib"):
    assert budget[key] == spec["budget"][key]
assert budget["sampled_peak_process_tree_mib"] < budget["process_memory_mib"]
assert budget["seconds"] < budget["timeout_seconds"]
assert new["config"]["xla_flags"] == original["config"]["xla_flags"]
assert new["reverse_compiler_options"] == {"xla_backend_optimization_level": 0}
for key, value in original["config"].items():
    if key not in ("xla_flags", "execution_variant", "artifact_directory"):
        assert new["config"][key] == value, key
assert new["provenance"]["versions"] == original["provenance"]["versions"]
assert new["provenance"]["native_extensions"] == original["provenance"]["native_extensions"]
metadata_name = "benchmarks/ad_demos/provenance.py"
assert set(original["provenance"]["source_sha256"]) <= set(new["provenance"]["source_sha256"])
additional_sources = {}
for name, digest in new["provenance"]["source_sha256"].items():
    if name.endswith("/triage.py"):
        continue
    assert ref(name)["sha256"] == digest, name
    if name == metadata_name:
        assert digest == metadata["metadata_compatibility"]["after_sha256"]
        assert original["provenance"]["source_sha256"][name] == metadata["metadata_compatibility"]["before_sha256"]
        assert metadata["metadata_compatibility"]["matches_controlled_function_ast"]
    elif name in original["provenance"]["source_sha256"]:
        assert digest == original["provenance"]["source_sha256"][name]
    else:
        additional_sources[name] = digest
assert set(additional_sources) == {"benchmarks/ad_demos/" + name + ".py" for name in
                                    ("passage", "passage_preflight", "passage_forward", "passage_rest_diagnosis", "native_reverse_regression")}

boundaries = []
assert [row["boundary"] for row in new["tangents"]] == [0, 10, 20, 30]
for row in new["tangents"]:
    previous = next(item for item in old["tangents"] if item["boundary"] == row["boundary"])
    verify(row["arrays"])
    verify(previous["arrays"])
    with np.load(row["arrays"]["path"]) as a, np.load(previous["arrays"]["path"]) as b:
        assert set(a.files) == set(b.files) and len(a.files) == 248
        assert all(a[name].tobytes() == b[name].tobytes() for name in a.files)
    boundaries.append(dict(boundary=row["boundary"], bitwise_primal_fields=124, bitwise_tangent_fields=124))

windows = []
assert [(row["start"], row["end"]) for row in new["windows"]] == [(20, 30), (10, 20), (0, 10)]
for row in new["windows"]:
    verify(row["arrays"])
    frames = [next(item["arrays"]["path"] for item in new["tangents"] if item["boundary"] == boundary)
              for boundary in (row["start"], row["end"])]
    with np.load(row["arrays"]["path"]) as gradients, np.load(frames[0]) as before, np.load(frames[1]) as after:
        names_before = [name.removeprefix("tangent_") for name in before.files if name.startswith("tangent_")]
        assert len(names_before) == 124
        forward = float(np.sum([np.sum(gradients["terminal_" + name].astype(np.longdouble) * after["tangent_" + name].astype(np.longdouble), dtype=np.longdouble)
                                for name in names_before], dtype=np.longdouble))
        reverse = float(np.sum([np.sum(gradients["gradient_" + name].astype(np.longdouble) * before["tangent_" + name].astype(np.longdouble), dtype=np.longdouble)
                                for name in names_before], dtype=np.longdouble))
    assert forward == row["jvp_contraction"] and reverse == row["adjoint_contraction"]
    assert np.isclose(forward, reverse, rtol=1e-5, atol=1e-9)
    assert len(row["endpoint_comparisons"]) == 124 and all(item["bitwise_equal"] for item in row["endpoint_comparisons"])
    windows.append(dict(start=row["start"], end=row["end"], jvp=forward, adjoint=reverse, passes=True))

audit = original["metrics"]["gradient_audits"][0]
assert new["direction"] == audit["direction"]
contraction = float(np.dot(np.asarray(new["gradient"]), np.asarray(new["direction"])))
assert np.isclose(contraction, new["adjoint_contraction"], rtol=1e-15, atol=1e-15)
assert np.isclose(contraction, windows[-1]["adjoint"], rtol=1e-12, atol=1e-12)
assert np.isclose(contraction, old["jvp"], rtol=1e-5, atol=1e-9)
assert not np.isclose(audit["derivative"], old["jvp"], rtol=1e-5, atol=1e-9)
assert new["jvp_value"] == new["vjp_value"] == audit["value"] == 1.0
assert new["jvp"] == old["jvp"]
assert new["completed_case"] is False
result = dict(status="passed", producer=ref(__file__), parents=[ref(root / name) for name in names],
              additional_passage_sources=additional_sources,
              windows=windows, boundaries=boundaries, control_gradient_contraction=contraction,
              native_jvp=new["jvp"], original_adjoint=audit["derivative"], resource_budget=budget,
              original_rtol=1e-5, original_atol=1e-9, new_ocean_steps=0,
              production_numerical_change_adopted=False, completed_case=False,
              retained_original_finite_difference_scales=[sample["epsilon"] for sample in audit["samples"]],
              scope="The selective reverse-only backend-opt0 execution passes the saved zero-control native thirty-day inverse transpose and all three full-state ten-step checkpoint windows. Boundary primals and tangents remain bitwise identical. Process-wide XLA flags and ordinary/tangent compilation are unchanged. This is a scoped reverse-executable workaround. The original finite-scale failures, fitted-point checks, useful finite-update gates, and cause investigation remain open.",
              seconds=time.perf_counter() - started)
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: result[key] for key in ("status", "control_gradient_contraction", "native_jvp", "seconds")}))
