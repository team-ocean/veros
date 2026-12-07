"""Reconstruct native window and initial-control transpose contractions."""

from pathlib import Path
import hashlib
import json

import numpy as np

root = Path(__file__).resolve().parent
parent_path = root / "geometry-inverse-transpose-localization-gpu/result.json"
parent = json.loads(parent_path.read_text())
output = root / "geometry-inverse-transpose-contractions.json"
assert not output.exists() and parent["status"] == "measured"
for reference in (parent["producer"], parent["parent"], *[row["arrays"] for row in parent["tangents"]],
                  *[row["arrays"] for row in parent["windows"]]):
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
frames = {row["boundary"]: row["arrays"]["path"] for row in parent["tangents"]}
assert set(frames) == {0, 10, 20, 30}


def contraction(seed_path, seed_prefix, frame_path):
    terms, magnitudes = [], []
    with np.load(seed_path) as seed, np.load(frame_path) as frame:
        names = [name[len(seed_prefix):] for name in seed.files if name.startswith(seed_prefix)]
        assert set(names) == {name[8:] for name in frame.files if name.startswith("tangent_")}
        for name in names:
            a, b = seed[seed_prefix + name], frame["tangent_" + name]
            assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            product = a.astype(np.longdouble) * b.astype(np.longdouble)
            term = np.sum(product, dtype=np.longdouble)
            magnitude = np.sum(abs(product), dtype=np.longdouble)
            terms.append(term)
            magnitudes.append(magnitude)
        total = np.sum(np.array(terms, dtype=np.longdouble), dtype=np.longdouble)
        absolute_sum = np.sum(np.array(magnitudes, dtype=np.longdouble), dtype=np.longdouble)
    return dict(value=float(total), absolute_product_sum=float(absolute_sum),
                cancellation_ratio=float(absolute_sum / abs(total)) if total else None,
                terms=[dict(field=name, value=float(term), absolute_product_sum=float(magnitude))
                       for name, term, magnitude in zip(names, terms, magnitudes)])


windows = []
for row in parent["windows"]:
    initial = contraction(row["arrays"]["path"], "gradient_", frames[row["start"]])
    final = contraction(row["arrays"]["path"], "terminal_", frames[row["end"]])
    windows.append(dict(start=row["start"], end=row["end"], initial=initial, terminal=final,
                        difference=initial["value"] - final["value"],
                        transpose_matches=bool(np.isclose(initial["value"], final["value"], rtol=1e-5, atol=1e-9)),
                        endpoint_bitwise_equal=all(item["bitwise_equal"] for item in row["endpoint_comparisons"]),
                        endpoint_maximum_relative_error=max(item["maximum_relative_error"] for item in row["endpoint_comparisons"])))
initial = next(row["initial"] for row in windows if row["start"] == 0)
control = float(np.dot(np.asarray(parent["gradient"], dtype=np.longdouble), np.asarray(parent["direction"], dtype=np.longdouble)))
report = dict(
    status="measured", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    windows=windows, initial_control_jvp_contraction=initial["value"], control_vjp_contraction=control,
    control_pullback_difference=control - initial["value"],
    control_pullback_matches=bool(np.isclose(control, initial["value"], rtol=1e-5, atol=1e-9)),
    loss_jvp=parent["jvp"], loss_vjp=parent["adjoint_contraction"],
    longdouble_epsilon=float(np.finfo(np.longdouble).eps), new_ocean_steps=0, completed_case=False,
    scope="Independent extended-precision contractions of saved float64 physical tangents and cotangents. "
          "Check each ten-step native map and the initial control pullback separately. Runtime parameter "
          "directions vanish for these geometry-only controls. Report cancellation ratios; this is not "
          "arbitrary-precision dynamics, a proof of a unique cause, or a complete inverse/case acceptance.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print("Native window contractions", [(row["start"], row["end"], row["difference"]) for row in windows])
print("Initial control pullback", report["control_pullback_difference"])
