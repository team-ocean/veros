"""Unimplemented reference responses must fail before costly ocean setup."""

import pytest


@pytest.mark.parametrize("response", ("equilibrium", "seasonal", "statistics"))
def test_unvalidated_geometry_reference_mode_stops_before_ocean_setup(monkeypatch, response):
    from benchmarks.ad_demos import research
    from benchmarks.ad_demos.common import Checks

    def expensive(*args, **kwargs):
        raise AssertionError("Unimplemented reference allocated an ocean experiment")

    monkeypatch.setattr(research, "ResearchOcean", expensive)
    with pytest.raises(NotImplementedError, match="validated response providers"):
        research.run("geometry_" + response, dict(mode="study", setup="global_4deg"), Checks())


def test_geometry_inventory_distinguishes_finite_api_from_unimplemented_responses(monkeypatch, tmp_path):
    from benchmarks.ad_demos import triage
    from benchmarks.ad_demos.matrix import CASES

    monkeypatch.setattr(triage, "CASES", {key: value for key, value in CASES.items() if value.task == "geometry"})
    report = triage.inventory(tmp_path)
    assert report["counts"] == dict(unverified_configuration=2, missing_reference_response=3)
    for row in report["cases"]:
        assert not row["missing_methods"]
        assert row["reference_response_implemented"] == (row["case"] in ("geometry_local", "geometry_trajectory"))
        assert row["outcome"] != "all_checks_passed"


def test_geometry_inventory_retains_resource_stop_without_accepting_partial_results(monkeypatch, tmp_path):
    import json
    from benchmarks.ad_demos import triage
    from benchmarks.ad_demos.matrix import CASES

    monkeypatch.setattr(triage, "CASES", {"geometry_local": CASES["geometry_local"]})
    directory = tmp_path / "optimization-continuation/geometry-local-current"
    directory.mkdir(parents=True)
    (directory / "result.json").write_text(json.dumps(dict(status="running", checks=[])))
    guard = directory.parent / "geometry-local-current-guard.json"
    guard.write_text(json.dumps(dict(status="resource_stop", stop_reason="process_memory_limit")))
    result = triage.inventory(tmp_path)
    assert result["counts"] == dict(unverified_configuration=1)
    attempt = result["cases"][0]["attempts"][0]
    assert attempt["producer_status"] == "running"
    assert attempt["guard_status"] == "resource_stop"
    assert attempt["stop_reason"] == "process_memory_limit"
    assert result["cases"][0]["evidence"] == [attempt["evidence"]]
