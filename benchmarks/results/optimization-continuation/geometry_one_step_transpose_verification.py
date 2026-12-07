"""Verify the native one-step adjoint failure and independent FD discrimination."""

from pathlib import Path
import hashlib
import json
import math

import numpy as np

root = Path(__file__).resolve().parent
output = root / "geometry-one-step-transpose-verification.json"
assert not output.exists()
names = (
    "geometry-native-step-checkpoint-reverse-reserve-gpu/result",
    "geometry-native-step-checkpoint-reverse-reserve-gpu-guard",
    "geometry-native-step-finite-difference-gpu/result",
    "geometry-native-step-finite-difference-gpu-guard",
    "geometry-native-step-jvp-primal-gpu/result",
    "geometry-inverse-transpose-localization-gpu/result",
    "geometry-native-step-host-pullback-gpu/result",
    "geometry-native-step-host-pullback-gpu-guard",
    "geometry-native-step-host-pullback-released-gpu/result",
    "geometry-native-step-host-pullback-released-gpu-guard",
    "geometry-native-step-visible-reverse-gpu/result",
    "geometry-native-step-visible-reverse-gpu-guard",
    "geometry-native-neutral-transpose-gpu/result",
    "geometry-native-neutral-transpose-gpu-guard",
    "geometry-native-stage-callback-gpu/result",
    "geometry-native-stage-callback-gpu-guard",
    "geometry-stage-callback-difference",
)
reports = [json.loads((root / (name + ".json")).read_text()) for name in names]
reverse, reverse_guard, fd, fd_guard, jvp, localization, host, host_guard, released, released_guard, visible, visible_guard, neutral, neutral_guard, callback, callback_guard, difference = reports


def verify(reference):
    with Path(reference["path"]).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == reference["sha256"]


for report in (reverse, fd, jvp, host, released, visible, neutral, callback, difference):
    verify(report["producer"])
    if "parent" in report:
        verify(report["parent"])
    for path, digest in report.get("provenance", {}).get("source_sha256", {}).items():
        if not path.endswith("/triage.py"):
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
assert reverse["status"] == fd["status"] == jvp["status"] == "measured"
assert reverse_guard.get("status") is None and "stop_reason" not in reverse_guard
assert fd_guard.get("status") is None and "stop_reason" not in fd_guard
assert len(reverse["modes"]) == 1 and reverse["modes"][0]["mode"] == "checkpoint"
mode = reverse["modes"][0]
assert not mode["transpose_matches"]
assert jvp["jvp_primal_bitwise_equal"] and fd["canonical_primal_bitwise_equal"]
verify(mode["gradient"])
verify(jvp["tangent"])
frame = next(row["arrays"] for row in localization["tangents"] if row["boundary"] == 0)
window = next(row["arrays"] for row in localization["windows"] if row["start"] == 0)
verify(frame)
verify(window)
with np.load(mode["gradient"]["path"]) as gradient, np.load(frame["path"]) as initial:
    products = [gradient[name].astype(np.longdouble) * initial["tangent_" + name].astype(np.longdouble) for name in gradient.files]
    assert all(np.isfinite(value).all() for value in products)
    adjoint = float(np.sum(np.asarray([np.sum(value, dtype=np.longdouble) for value in products], dtype=np.longdouble), dtype=np.longdouble))
    absolute_input = float(np.sum(np.asarray([np.sum(abs(value), dtype=np.longdouble) for value in products], dtype=np.longdouble), dtype=np.longdouble))
with np.load(jvp["tangent"]["path"]) as product, np.load(window["path"]) as seed:
    terms = [np.sum(product[name].astype(np.longdouble) * seed["terminal_" + name].astype(np.longdouble), dtype=np.longdouble) for name in product.files]
    forward = float(np.sum(np.asarray(terms, dtype=np.longdouble), dtype=np.longdouble))
assert math.isclose(forward, jvp["jvp_contraction"], rel_tol=1e-13, abs_tol=1e-13)
assert math.isclose(adjoint, mode["contraction"], rel_tol=1e-13, abs_tol=1e-13)
assert not np.isclose(forward, adjoint, rtol=1e-5, atol=1e-9)
assert fd["jvp_contraction"] == forward and fd["adjoint_contraction"] == mode["contraction"]
assert fd["original_rtol"] == 1e-5 and fd["original_atol"] == 1e-9 and fd["new_ad_products"] == 0
assert [row["scale"] for row in fd["samples"]] == fd["scales"][:len(fd["samples"])]
for row in fd["samples"]:
    reconstructed = (np.longdouble(row["plus_difference"]) - np.longdouble(row["minus_difference"])) / (2 * np.longdouble(row["scale"]))
    assert math.isclose(float(reconstructed), row["finite_difference"], rel_tol=1e-13, abs_tol=1e-13)
    assert row["matches_jvp"] == bool(np.isclose(row["finite_difference"], forward, rtol=1e-5, atol=1e-9))
    assert row["matches_vjp"] == bool(np.isclose(row["finite_difference"], mode["contraction"], rtol=1e-5, atol=1e-9))
last = fd["samples"][-2:]
assert len(last) == 2 and fd["strict_plateau_resolved"] and fd["resolved_product"] == "jvp"
assert all(row["matches_jvp"] and not row["matches_vjp"] and row["topology_bitwise_equal"] for row in last)
assert abs(last[1]["finite_difference"] - last[0]["finite_difference"]) < (1e-9 + 1e-5*abs(forward))/4
assert fd["new_ocean_steps"] == 1 + 2*len(fd["samples"]) == 11
for report, guard in ((host, host_guard), (released, released_guard)):
    assert report["modes"] == [] and report["phase"] == "host_reverse"
    assert len(report["host_primal_comparisons"]) == 124 and all(row["bitwise_equal"] for row in report["host_primal_comparisons"])
    assert guard["status"] == "resource_stop" and guard["stop_reason"] == "process_memory_limit"
assert released["host_forward_released_rss_mib"] < released["host_forward_rss_mib"]
assert visible["modes"] == [] and visible["phase"] == "visible_primal"
assert visible_guard["status"] == "resource_stop" and visible_guard["stop_reason"] == "available_memory_reserve"
assert neutral["status"] == "measured" and neutral["transpose_matches"]
assert neutral_guard.get("status") is None
verify(neutral["gradient"])
verify(neutral["products"])
with np.load(neutral["products"]["path"]) as arrays:
    fields = [name[8:] for name in arrays.files if name.startswith("tangent_")]
    neutral_forward = float(sum(np.sum(arrays["tangent_"+name].astype(np.longdouble)*arrays["seed_"+name].astype(np.longdouble), dtype=np.longdouble) for name in fields))
with np.load(neutral["gradient"]["path"]) as gradient, np.load(frame["path"]) as initial:
    neutral_reverse = float(sum(np.sum(gradient[name].astype(np.longdouble)*initial["tangent_"+name].astype(np.longdouble), dtype=np.longdouble) for name in gradient.files))
assert math.isclose(neutral_forward, neutral["jvp_contraction"], rel_tol=1e-13, abs_tol=1e-13)
assert math.isclose(neutral_reverse, neutral["adjoint_contraction"], rel_tol=1e-13, abs_tol=1e-13)
assert callback["status"] == "measured" and not callback["matched_native_products"]
assert not callback["primal_bitwise_equal"] and not callback["tangent_bitwise_equal"]
assert callback_guard.get("status") is None and difference["native_stage_reverse_admitted"] is False
for row in callback["stages"]:
    verify(row["arrays"])
assert abs(difference["retained_eke_cotangent_contraction_difference"]) < 1e-12
report = dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(root / (name + ".json")), sha256=hashlib.sha256((root / (name + ".json")).read_bytes()).hexdigest()) for name in names],
    horizon_steps=1, native_jvp_contraction=forward, native_adjoint_contraction=adjoint,
    original_rtol=1e-5, original_atol=1e-9, native_transpose_matches=False,
    transpose_gap=adjoint-forward, adjoint_input_cancellation_ratio=absolute_input/abs(adjoint),
    ordinary_fd_supports="jvp", ordinary_fd_resolved_scales=[row["scale"] for row in last],
    original_physical_control_direction=localization["direction"], original_coarse_topology_preserved=True,
    fd_new_ocean_steps=11, original_full_trajectory_gate_cleared=False, completed_case=False,
    host_vjp_primal_bitwise_fields=124, neutral_component_seed_test_passed=True,
    stage_callback_replay_accepted=False, new_ocean_steps=0,
    scope="Independently reconstruct saved native one-step JVP/VJP contractions and the ordinary physical-control "
          "FD discrimination. The unchanged transpose gate fails; the declared two-scale strict plateau supports "
          "JVP and excludes VJP. Preserve host/visible reverse resource stops and reject the stage instrumentation's "
          "failed bitwise parity. Neutral coefficient agreement is for its tested seed only. No unique primitive "
          "cause, complete trajectory derivative or geometry matrix cell is accepted.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print("Verified one-step native adjoint counterexample; ordinary FD supports JVP and rejects VJP.")
