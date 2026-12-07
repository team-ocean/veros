"""Verify the native single-salinity-entry adjoint counterexample and factorization."""

from pathlib import Path
import ast
import copy
import hashlib
import json
import math

import numpy as np

root = Path(__file__).resolve().parent
output = root / "geometry-salt-cell-verification.json"
assert not output.exists()
parents = []


def read(name):
    path = root / (name + ".json")
    parents.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return json.loads(path.read_text())


def verify(reference):
    with Path(reference["path"]).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == reference["sha256"]


def sources(report):
    verify(report["producer"])
    for key in ("parent", "original_jvp", "original_reverse", "decomposition_parent", "ordinary_reference",
                "primal_reference", "prior_localization"):
        if key in report:
            verify(report[key])
    for reference in report.get("input_evidence", []):
        verify(reference)
    for path, digest in report.get("provenance", {}).get("source_sha256", {}).items():
        if not path.endswith("/triage.py"):
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path


def close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=1e-13, abs_tol=1e-13)


def contraction(arrays, seed):
    terms = [np.sum(arrays[name].astype(np.longdouble)*seed["terminal_"+name].astype(np.longdouble),
                    dtype=np.longdouble) for name in arrays.files]
    return float(np.sum(np.asarray(terms, dtype=np.longdouble), dtype=np.longdouble))


fields = read("geometry-native-step-input-fields-gpu/result")
fields_guard = read("geometry-native-step-input-fields-gpu-guard")
local = read("geometry-native-step-salt-localization-unique-gpu/result")
local_guard = read("geometry-native-step-salt-localization-unique-gpu-guard")
prior_local = read("geometry-native-step-salt-localization-gpu/result")
fd = read("geometry-native-step-salt-cell-finite-difference-gpu/result")
fd_guard = read("geometry-native-step-salt-cell-finite-difference-gpu-guard")
capture = read("geometry-native-post-momentum-capture-gpu/result")
capture_guard = read("geometry-native-post-momentum-capture-gpu-guard")
suffix = read("geometry-native-thermo-suffix-propagated-salt-gpu/result")
suffix_guard = read("geometry-native-thermo-suffix-propagated-salt-gpu-guard")
manual_suffix = read("geometry-native-thermo-suffix-salt-gpu/result")
manual_guard = read("geometry-native-thermo-suffix-salt-gpu-guard")
reverse = read("geometry-native-step-checkpoint-reverse-reserve-gpu/result")
localization = read("geometry-inverse-transpose-localization-gpu/result")
for report in (fields, local, prior_local, fd, capture, suffix, manual_suffix, reverse):
    sources(report)
for guard in (fields_guard, local_guard, fd_guard, capture_guard):
    assert guard.get("status") is None and "stop_reason" not in guard
assert fields["status"] == local["status"] == fd["status"] == capture["status"] == "measured"
assert fields["decomposition_admitted"] and fields["expected_fields_complete"]
assert fields["zero_maximum_absolute_product"] == 0 and fields["new_reverse_products"] == 0
assert len(fields["samples"]) == len(fields["active_input_fields"]) == 21
assert fields["new_jvp_products"] == 23
frame = next(row["arrays"] for row in localization["tangents"] if row["boundary"] == 0)
window = next(row["arrays"] for row in localization["windows"] if row["start"] == 0)
gradient = reverse["modes"][0]["gradient"]
for reference in (frame, window, gradient):
    verify(reference)
with np.load(frame["path"]) as initial, np.load(gradient["path"]) as grad, np.load(window["path"]) as seed:
    active = [name for name in grad.files if np.any(initial["tangent_"+name])]
    assert active == fields["active_input_fields"]
    for row in fields["samples"]:
        name = row["field"]
        expected = float(np.sum(grad[name].astype(np.longdouble)*initial["tangent_"+name].astype(np.longdouble), dtype=np.longdouble))
        assert expected == row["saved_adjoint_contraction"]
        close(row["gap"], expected-row["jvp_contraction"])
        assert row["transpose_matches"] == bool(np.isclose(expected, row["jvp_contraction"], rtol=1e-5, atol=1e-9))
        assert row["primal_bitwise_equal"]
        if "tangent" in row:
            verify(row["tangent"])
            with np.load(row["tangent"]["path"]) as product:
                close(contraction(product, seed), row["jvp_contraction"])
    forward_sum = float(np.sum(np.asarray([row["jvp_contraction"] for row in fields["samples"]], dtype=np.longdouble)))
    reverse_sum = float(np.sum(np.asarray([row["saved_adjoint_contraction"] for row in fields["samples"]], dtype=np.longdouble)))
    close(forward_sum, fields["summed_jvp_contraction"])
    close(reverse_sum, reverse["modes"][0]["contraction"])
    assert np.isclose(forward_sum, fields["full_jvp_contraction"], rtol=1e-9, atol=1e-10)
    assert local["decomposition_admitted"] and local["all_partitions_additive"]
    rows = {row["label"]: row for row in local["samples"]}
    for old, row in zip(prior_local["samples"], local["samples"]):
        for key in ("label", "bounds", "jvp_contraction", "saved_adjoint_contraction", "gap", "primal_bitwise_equal"):
            assert old[key] == row[key]
        bounds = tuple(slice(start, end) for start, end in row["bounds"])
        expected = float(np.sum(grad["salt"][bounds].astype(np.longdouble)*initial["tangent_salt"][bounds].astype(np.longdouble), dtype=np.longdouble))
        close(expected, row["saved_adjoint_contraction"])
        if "tangent" in row:
            verify(row["tangent"])
            with np.load(row["tangent"]["path"]) as product:
                close(contraction(product, seed), row["jvp_contraction"])
    for partition in local["partitions"]:
        parent = rows[partition["parent"]]
        children = [rows[label] for label in partition["children"]]
        for key, rtol, atol in (("jvp_contraction", 1e-9, 1e-10), ("saved_adjoint_contraction", 1e-13, 1e-13)):
            total = float(np.sum(np.asarray([row[key] for row in children], dtype=np.longdouble)))
            assert np.isclose(total, parent[key], rtol=rtol, atol=atol)
    selected = local["selected"]
    index = tuple(selected["index"])
    amplitude = float(initial["tangent_salt"][index])
    assert amplitude == selected["input_tangent"]
    assert float(initial["value_salt"][index]) == selected["initial_salinity"]
    assert float(initial["value_xt"][index[0]]) == selected["longitude"]
    assert float(initial["value_yt"][index[1]]) == selected["latitude"]
    assert float(initial["value_zt"][index[2]]) == selected["depth"]
    expected_reverse = float(np.longdouble(grad["salt"][index])*np.longdouble(amplitude))
    assert expected_reverse == selected["saved_adjoint_contraction"] == fd["adjoint_contraction"]
    verify(selected["tangent"])
    with np.load(selected["tangent"]["path"]) as product:
        forward = contraction(product, seed)
        assert forward == selected["jvp_contraction"] == fd["jvp_contraction"]
        assert not np.isclose(forward, expected_reverse, rtol=1e-5, atol=1e-9)
        assert suffix["tangent_bitwise_equal"] and suffix["ordinary_bitwise_equal"] and suffix["jvp_primal_bitwise_equal"]
        verify(suffix["tangent"])
        with np.load(suffix["tangent"]["path"]) as staged:
            assert set(staged.files) == set(product.files)
            assert all(staged[name].tobytes() == product[name].tobytes() for name in product.files)
        assert suffix["jvp_contraction"] == forward
        verify(suffix["prefix_tangent"])
        with np.load(suffix["prefix_tangent"]["path"]) as prefix:
            assert [name for name in prefix.files if np.any(prefix[name])] == ["salt"]
            assert np.count_nonzero(prefix["salt"]) == 1 and float(prefix["salt"][index]) == amplitude
            for name in ("dv_cor", "forc_tke_surface"):
                assert not np.any(product[name]) and np.any(np.signbit(product[name]))
                assert prefix[name].tobytes() == product[name].tobytes()
    with np.load(capture["snapshots"][0]["arrays"]["path"]) as stage:
        assert stage["salt"].tobytes() == initial["value_salt"].tobytes()

assert fd["new_ad_products"] == 0 and fd["original_rtol"] == 1e-5 and fd["original_atol"] == 1e-9
assert fd["canonical_primal_bitwise_equal"] and fd["strict_plateau_resolved"] and fd["resolved_product"] == "jvp"
for row in fd["samples"]:
    finite = float((np.longdouble(row["plus_difference"])-np.longdouble(row["minus_difference"]))/
                   (2*np.longdouble(row["scale"])))
    close(finite, row["finite_difference"])
    assert row["matches_jvp"] == bool(np.isclose(finite, forward, rtol=1e-5, atol=1e-9))
    assert row["matches_vjp"] == bool(np.isclose(finite, expected_reverse, rtol=1e-5, atol=1e-9))
last = fd["samples"][-2:]
assert all(row["matches_jvp"] and not row["matches_vjp"] and row["topology_bitwise_equal"] for row in last)
assert abs(last[1]["finite_difference"]-last[0]["finite_difference"]) < (1e-9+1e-5*abs(forward))/4
assert fd["new_ocean_steps"] == 1+2*len(fd["samples"]) == 11
assert capture["selected_prefix_identity_verified"] and capture["baseline_endpoint_bitwise_equal"]
assert len(capture["snapshots"]) == 3 and all(row["solver_ok"] for row in capture["snapshots"])
for snapshot in capture["snapshots"]:
    verify(snapshot["arrays"])
with np.load(capture["snapshots"][0]["arrays"]["path"]) as arrays:
    baseline = {name: arrays[name] for name in arrays.files}
for snapshot in capture["snapshots"][1:]:
    with np.load(snapshot["arrays"]["path"]) as arrays:
        assert [name for name in arrays.files if arrays[name].tobytes() != baseline[name].tobytes()] == ["salt"]
        assert np.count_nonzero(arrays["salt"]-baseline["salt"]) == 1
assert suffix["prefix_primal_bitwise_equal"] and suffix["prefix_nonzero_tangent_fields"] == ["salt"]
for key in ("prefix_map", "suffix_override"):
    metadata = suffix[key]
    for name in ("original_source", "helper", "prefix_source" if key == "prefix_map" else "suffix_source"):
        verify(metadata[name])
    assert metadata["adopted"] is False
original_path = suffix["prefix_map"]["original_source"]["path"]
original = next(node for node in ast.walk(ast.parse(Path(original_path).read_text()))
                if isinstance(node, ast.FunctionDef) and node.name == "_step_dynamics")
prefix = ast.parse(Path(suffix["prefix_map"]["prefix_source"]["path"]).read_text()).body[0]
tail = ast.parse(Path(suffix["suffix_override"]["suffix_source"]["path"]).read_text()).body[0]


def main(node):
    return next(statement for statement in node.body if isinstance(statement, ast.With)
                and any(ast.unparse(item.context_expr) == "state.timers['main']" for item in statement.items))


restored = copy.deepcopy(tail)
main(restored).body[:0] = copy.deepcopy(main(prefix).body)
assert ast.dump(restored) == ast.dump(original)
assert suffix_guard["status"] == "resource_stop" and suffix_guard["stop_reason"] == "available_memory_reserve"
assert suffix_guard["resource_budget"]["available_reserve_mib"] == 1500
assert suffix["phase"] == "suffix_salt_reverse" and "gradient" not in suffix
assert manual_suffix["status"] == "error" and manual_guard["status"] == "error"
assert sorted(row["field"] for row in manual_suffix["tangent_comparisons"] if not row["bitwise_equal"]) == ["dv_cor", "forc_tke_surface"]
invalid_prior_references = []
for row in prior_local["samples"]:
    if "tangent" in row and hashlib.sha256(Path(row["tangent"]["path"]).read_bytes()).hexdigest() != row["tangent"]["sha256"]:
        invalid_prior_references.append(row["label"])
assert invalid_prior_references
salt = next(row for row in fields["samples"] if row["field"] == "salt")
report = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=parents, active_input_fields=21, field_jvp_products=23, field_additivity_gap=fields["jvp_additivity_gap"],
    salt_input_gap=salt["gap"], localization_jvp_products=local["new_jvp_products"],
    selected_index=list(index), longitude=selected["longitude"], latitude=selected["latitude"], depth=selected["depth"],
    selected_jvp_contraction=forward, selected_checkpoint_contraction=expected_reverse,
    selected_transpose_matches=False, selected_gap=expected_reverse-forward,
    ordinary_fd_supports="jvp", ordinary_fd_scales=[row["scale"] for row in last], fd_new_ocean_steps=11,
    corrected_localization_scalar_repeatability=True, rejected_prior_leaf_references=invalid_prior_references,
    prefix_primal_bitwise_equal=True, prefix_nonzero_tangent_fields=["salt"],
    prefix_suffix_ast_reconstructs_native_method=True, suffix_primal_and_tangent_bitwise_equal=True,
    suffix_reverse_completed=False, original_full_gate_cleared=False, completed_case=False,
    scope="Independently reconstruct the forward-only input decomposition, single-entry salinity counterexample "
          "and ordinary FD discrimination. Reject the overwritten earlier leaf reference. Verify unchanged native "
          "prefix/suffix syntax, actual prefix tangent including signed zeros, and full suffix primal/tangent replay. "
          "The suffix reverse remains resource-stopped, so no unique primitive cause or complete trajectory is accepted.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: value for key, value in report.items() if key not in ("parents", "producer", "scope")}))
