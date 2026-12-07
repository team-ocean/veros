"""Independently audit the early frozen-physics midpoint measurements."""

from pathlib import Path
import hashlib
import json
import zipfile
import numpy as np

root = Path(__file__).parent
output = root / "wgrid-midpoint-verification.json"
assert not output.exists()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(ref):
    path = Path(ref["path"])
    assert reference(path)["sha256"] == ref["sha256"], path
    return path


def load(name):
    path = root / name / "products.json"
    report = json.loads(path.read_text())
    assert report["status"] == "measured" and report["reproduces_saved_primal_and_tangent"]
    checked(report["producer"])
    for ref in report["inputs"] + report.get("snapshots", []):
        checked(ref)
    parent = json.loads(checked(report["parent"]).read_text())
    assert report["provenance"]["source_sha256"] == parent["provenance"]["source_sha256"]
    with zipfile.ZipFile(report["provenance"]["source_snapshot"]) as archive:
        assert {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()} == report["provenance"]["source_sha256"]
    return report, parent, reference(path)


later, parent, later_ref = load("wgrid-midpoint-probe")
origin, same_parent, origin_ref = load("wgrid-midpoint-origin-probe")
assert parent == same_parent
branches = []
for index, row in enumerate(origin["pairs"]):
    epsilon = row["epsilon"]
    snapshots = []
    for label in ("base", "plus", "minus"):
        path = root / "wgrid-midpoint-origin-probe" / f"day-2-{label}-{index}.npz"
        with np.load(path) as data:
            snapshots.append({name: data[name] for name in ("tke", "tangent_tke", "tau", "maskW")})
    base, plus, minus = snapshots
    tau = int(base["tau"])
    wet = base["maskW"][2:-2, 2:-2].astype(bool)
    values = [d["tke"][2:-2, 2:-2, :, tau] for d in snapshots]
    tangent = base["tangent_tke"][2:-2, 2:-2, :, tau]
    crossing = ((values[1] > 0) != (values[2] > 0)) & wet
    assert int(np.sum(crossing)) == row["incoming_positivity_crossings"]
    points = []
    for location in np.argwhere(crossing):
        loc = tuple(location)
        points.append(dict(index=location.tolist(), base=float(values[0][loc]), plus=float(values[1][loc]),
                           minus=float(values[2][loc]), tangent=float(tangent[loc]),
                           incoming_secant=float((values[1][loc] - values[2][loc]) / (2 * epsilon))))
    branches.append(dict(epsilon=epsilon, crossing_points=points))

    # Recompute the accumulated error from independent preserved endpoint arrays.
    endpoint_day = 4
    source = next(ref for ref in parent["frontier_snapshots"] if Path(ref["path"]).name == "frontier-4-base.npz")
    with np.load(checked(source)) as data:
        endpoint_tau = int(data["tau"])
        endpoint_mask = data["maskW"][2:-2, 2:-2].astype(bool)
        exact = data["tangent_tke"][2:-2, 2:-2, :, endpoint_tau][endpoint_mask]
    signed = []
    for sign in ("plus", "minus"):
        source = next(ref for ref in parent["frontier_snapshots"] if Path(ref["path"]).name == f"frontier-4-{sign}-{index}.npz")
        with np.load(checked(source)) as data:
            signed.append(data["tke"][2:-2, 2:-2, :, endpoint_tau][endpoint_mask])
    observed = (signed[0] - signed[1]) / (2 * epsilon)
    relative = float(np.linalg.norm(observed - exact) / np.linalg.norm(exact))
    np.testing.assert_allclose(relative, parent["measurements"][-1]["pairs"][index]["fields"]["tke"]["relative_error"], rtol=1e-12)

assert len(branches[0]["crossing_points"]) == 1
assert branches[0]["crossing_points"][0]["tangent"] == 0
assert not branches[1]["crossing_points"] and not branches[2]["crossing_points"]
scales = [row for row in origin["tangent_scale_sweep"] if row["epsilon"] >= 3e-6]
assert len(scales) == 3
assert all(not row["incoming_positivity_crossings"] for row in scales)
assert all(row["local_tangent_defect"]["fields"]["tke"]["relative_error"] < 2e-5 for row in scales)
assert all(row["original_local_defect"]["fields"]["tke"]["relative_error"] < 3e-5 for row in later["pairs"])
report = dict(
    status="passed", producer=reference(Path(__file__)), origin=origin_ref, later=later_ref,
    frozen_parent=origin["parent"], early_surface_branches=branches,
    verified=["Frozen physical source archives and complete saved input hashes", "Native replay of saved primal and tangent endpoints",
              "Independent day-two TKE positivity crossings and zero incoming tangent at the crossed cell",
              "Independent day-four accumulated TKE finite differences", "Local tangent scale sweep versus actual incoming secants"],
    finding="The day-three-to-four local TKE secant error is small compared with its transported incoming mismatch. On day two, the 1e-5 actual pair straddles zero in one surface cell at about 1e-23 while its control tangent there is zero. A direct one-step perturbation along the accumulated tangent has no TKE sign crossings and agrees locally within 2e-5 at three scales. These measurements are consistent with strong amplification of tiny numerical state differences; they neither establish a unique ten-year cause nor validate a remedy.",
    ten_year_derivative_verified=False, matrix_cases_cleared=0, new_ocean_operator_calls=0,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(status=report["status"], early_surface_branches=branches, ten_year_derivative_verified=False), indent=2))
