"""Reconstruct wrong native Redi matrices and their history derivatives."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

root = Path(__file__).resolve().parent
output = root / "geometry-coefficient-replay-reconstruction.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    path = Path(path)
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def verify(item):
    assert ref(item["path"])["sha256"] == item["sha256"]


paths = [root / name for name in ("geometry-transpose-observer-verification.json",
         "geometry-native-step-transpose-observer-gpu/result.json", "geometry-native-mixing-construction-reduction-gpu/result.json",
         "geometry-native-step-backend-opt0-jvp-gpu/result.json", "geometry-inverse-transpose-localization-gpu/result.json",
         "geometry-native-seed-partition-gpu/result.json")]
proof, observed, reduction, forward, local, partitions = [json.loads(path.read_text()) for path in paths]
assert proof["status"] == "passed" and proof["attribution_admitted"]
assert reduction["status"] == "measured" and reduction["all_reduced_transposes_match"]
verify(proof["producer"])
verify(reduction["producer"])
frame = next(row["arrays"] for row in local["tangents"] if row["boundary"] == 0)
tracers = next(row for row in partitions["trials"] if row["group"] == "tracers")
for item in (frame, tracers["gradient"], forward["ordinary"], reduction["input_arrays"]):
    verify(item)
for item in observed["transpose_records"]:
    verify(item)
with np.load(frame["path"]) as arrays:
    width = arrays["value_dzt"] * np.where(arrays["value_hfacT"][2:-2, 2:-2] > 0,
                                           arrays["value_hfacT"][2:-2, 2:-2], 1)
    spacing = arrays["value_dzw"]
with np.load(observed["transpose_records"][4]["path"]) as redi, np.load(forward["ordinary"]["path"]) as ordinary:
    effective = -redi["lower"][..., 1:] * width[..., :-1] * spacing[:-1] / 86400
    reference = ordinary["K_33"][2:-2, 2:-2, :-1]
    difference = effective - reference
    changed = abs(difference) > 1e-12
    indices = np.indices(changed.shape)
    lanes = (indices[0] * 40 * 15 + indices[1] * 15 + indices[2]) % 4
    lane_counts = np.bincount(lanes[changed], minlength=4).tolist()
    assert lane_counts == [0, 6409, 0, 0]
    assert np.all(difference[changed] < 0)
    # Reconstruct the other two diagonal operands from the same effective K33.
    delta = np.zeros_like(width)
    delta[..., :-1] = 86400 / spacing[:-1] * effective
    expected_diagonal = 1 + delta / width
    expected_diagonal[..., 1:] += delta[..., :-1] / width[..., 1:]
    with np.load(reduction["input_arrays"]["path"]) as data:
        mask, edge = data["mask"], data["edge"]
    expected_diagonal = np.where(edge, 1 + delta / width, expected_diagonal)
    expected_diagonal = np.where(mask, expected_diagonal, 1)
    lower = np.zeros_like(width)
    lower[..., 1:] = -delta[..., :-1] / width[..., 1:]
    lower = np.where(mask & ~edge, lower, 0)
    expected_upper = np.concatenate((lower[..., 1:], np.zeros_like(lower[..., :1])), axis=-1)
    diagonal_error = float(np.max(abs(expected_diagonal - redi["diagonal"])))
    upper_error = float(np.max(abs(expected_upper - redi["upper"])))
    assert diagonal_error < 1e-14 and upper_error < 1e-14
    maximum_coefficient_difference = float(np.max(abs(difference)))

rows = []
with np.load(reduction["input_arrays"]["path"]) as seeds, np.load(tracers["gradient"]["path"]) as gradients:
    for field, point, seed_name in (("dtemp", (87,29,5,0), "temperature_seed"), ("dsalt", (82,33,12,0), "salinity_seed")):
        x, y, z, _ = point
        column = (x - 2, y - 2)
        matrices = []
        for index in (4, 2):
            with np.load(observed["transpose_records"][index]["path"]) as record:
                a, b, c = [record[name][column] for name in ("lower", "diagonal", "upper")]
                matrices.append(np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1))
        derivative = float(-51840 * np.linalg.solve(matrices[0], np.linalg.solve(matrices[1], seeds[seed_name][column]))[z])
        original = float(gradients[field][point])
        assert np.isclose(derivative, original, rtol=1e-13, atol=1e-12)
        correct = next(row["dense_transpose"] for row in reduction["samples"] if row["field"] == field)
        assert not np.isclose(derivative, correct, rtol=1e-5, atol=1e-9)
        rows.append(dict(field=field, index=list(point), observed_matrix_derivative=derivative,
                         original_native_tracer_gradient=original, ordinary_matrix_derivative=correct))
result = dict(status="passed", producer=ref(__file__), parents=[ref(path) for path in paths],
              observer_gradient_replay_bitwise=True, changed_effective_redi_coefficients=int(np.count_nonzero(changed)),
              coefficient_counting_threshold=1e-12, flattened_native_interior_shape=[90,40,15],
              changed_flat_index_modulo_four_counts=lane_counts, all_substantial_changes_decrease_coefficient=True,
              maximum_coefficient_difference=maximum_coefficient_difference,
              diagonal_reconstruction_maximum_error=diagonal_error, upper_reconstruction_maximum_error=upper_error,
              samples=rows, new_ocean_steps=0, completed_case=False, seconds=time.perf_counter() - started,
              scope="Observed native Redi transpose operands consistently represent a different effective diffusivity. Their independently solved history derivatives reproduce the wrong native tracer gradients. All substantial coefficient changes occur at flattened interior index modulo four equal to one. This regular lane pattern narrows compiled execution diagnosis but does not identify a compiler pass or prove whether K33 calculation or matrix construction first differs.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: result[key] for key in ("status", "changed_effective_redi_coefficients", "changed_flat_index_modulo_four_counts", "seconds")}))
