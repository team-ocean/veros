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
