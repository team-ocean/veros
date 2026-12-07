"""Reference validation uses saved physical faces, not reported index budgets."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.ad_demos.triage import verify_reference_horizontal_geometry


def reference_report(tmp_path, damage=None):
    nc, ny, width = 4, 3, 20000.0
    data = dict(
        coarse_xu=np.arange(nc) * width,
        coarse_yu=np.arange(ny) * width,
        coarse_dxt=np.full(nc, width),
        coarse_dyt=np.full(ny, width),
        fine_xu=-width / 2 + np.arange(2 * nc) * width / 2,
        fine_yu=-width / 2 + np.arange(2 * ny) * width / 2,
        fine_dxt=np.full(2 * nc, width / 2),
        fine_dyt=np.full(2 * ny, width / 2),
    )
    if damage == "shift":
        data["fine_xu"] += width / 2
    elif damage == "missing":
        del data["coarse_xu"]
    elif damage == "interior_face":
        data["fine_yu"][3] += 0.1
    elif damage == "nonfinite":
        data["fine_dxt"][0] = np.nan
    path = tmp_path / "reference.npz"
    np.savez(path, **data)
    coarse = dict(nx=nc, ny=ny, coord_degree=False, x_origin=0.0, y_origin=0.0)
    fine = dict(nx=nc * 2, ny=ny * 2, coord_degree=False, x_origin=-width / 2, y_origin=-width / 2)
    if damage == "origin":
        fine["x_origin"] = 0.0
    ref = dict(
        dataset=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        native_fine_settings=fine,
        projection_horizontal_relative_error=0.0,
    )
    if damage == "hash":
        ref["sha256"] = "changed"
    if damage == "metadata":
        ref["projection_horizontal_relative_error"] = 0.5
    return dict(metrics=dict(model_settings=coarse, refined_reference=ref))


@pytest.mark.parametrize(
    "damage", (None, "shift", "missing", "interior_face", "nonfinite", "origin", "hash", "metadata")
)
def test_saved_face_alignment_is_independent_of_reported_conservation(tmp_path, damage):
    report = reference_report(tmp_path, damage)
    result = verify_reference_horizontal_geometry(report)
    assert result["valid"] == (damage is None)
    if damage is not None:
        assert result["reason"]


@pytest.mark.parametrize("residual", (None, 0.5, float("nan")))
def test_closure_stops_before_training_with_unresolved_reference_geometry(residual):
    from benchmarks.ad_demos.common import Checks
    from benchmarks.ad_demos.research import closure_training

    metadata = {} if residual is None else dict(projection_horizontal_relative_error=residual)
    reference = dict(source="refined_veros", refinement=2, metadata=metadata)
    prepared = SimpleNamespace(reference_tracer_tendencies=lambda *args, **kwargs: reference)
    response = SimpleNamespace(ocean=SimpleNamespace(prepared=prepared, initial=None))
    checks = Checks()
    with pytest.raises(ValueError, match="horizontal geometry"):
        closure_training(response, checks)
    assert checks.items[0]["name"] == "independent refined reference"
    assert not checks.items[0]["passed"]


@pytest.mark.parametrize(
    "damage",
    (None, "missing_check", "numeric_failure", "running", "false_green", "configuration", "source", "geometry"),
)
def test_corrected_closure_requires_original_program_and_bound_sources(tmp_path, damage):
    import copy
    import json
    import zipfile
    from benchmarks.ad_demos.triage import verify_aligned_finite_closure

    report = reference_report(tmp_path, "shift" if damage == "geometry" else None)
    report.update(
        demo="closure_local",
        config=dict(setup="adjusted_basin", mode="study", steps=None, artifact_directory="new"),
        status="failed",
        checks=[
            dict(name="finite-difference plateau", passed=True),
            dict(name="reference-tendency fit reduced by 90%", passed=False),
        ],
    )
    report["metrics"].update(grid_shape=[4, 3, 2], steps=1)
    contents = {"benchmarks/ad_demos/" + name + ".py": b"source" for name in ("research", "tracer_reference")}
    snapshot = tmp_path / "source.zip"
    with zipfile.ZipFile(snapshot, "w") as archive:
        for name, raw in contents.items():
            archive.writestr(name, raw)
    report["provenance"] = dict(
        source_snapshot=str(snapshot),
        source_sha256={name: hashlib.sha256(raw).hexdigest() for name, raw in contents.items()},
    )
    original = copy.deepcopy(report)
    original["config"]["artifact_directory"] = "old"
    if damage == "missing_check":
        report["checks"].pop()
    elif damage == "numeric_failure":
        report["checks"][0]["passed"] = False
    elif damage == "running":
        report["status"] = "running"
    elif damage == "false_green":
        report["status"] = "passed"
    elif damage == "configuration":
        report["config"]["steps"] = 1
    elif damage == "source":
        report["provenance"]["source_sha256"][next(iter(contents))] = "changed"
    (tmp_path / "new.json").write_text(json.dumps(report))
    (tmp_path / "old.json").write_text(json.dumps(original))
    result = verify_aligned_finite_closure(tmp_path, "new.json", "old.json")
    assert result["valid"] == (damage is None)
    if damage is not None:
        assert result["reason"]
