"""M0 evidence must preserve scientific failures and distinguish resource stops."""

import json
import sys

import numpy as np
import pytest

from benchmarks.ad_demos.baseline import checklist, guarded
from benchmarks.ad_demos.common import descend
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect, file_hash


def test_import_preserves_mpi_initialization_policy():
    from pathlib import Path
    import subprocess

    pytest.importorskip("mpi4py")
    program = (
        "import mpi4py, runpy; "
        "original = mpi4py.rc.initialize; "
        "runpy.run_path('test/ad_baseline_test.py'); "
        "assert mpi4py.rc.initialize == original"
    )
    subprocess.run([sys.executable, "-c", program], cwd=Path(__file__).parents[1], check=True, timeout=30)


def test_optimizer_diagnostics_preserve_the_update_and_detect_stopping():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    point = jnp.zeros(2)

    def objective(z):
        return jnp.sum((z - jnp.array([0.3, 0.4])) ** 2)

    original, original_history = descend(objective, point, iterations=24, radius=1)
    diagnostics = {}
    measured, measured_history = descend(objective, point, iterations=24, radius=1, diagnostics=diagnostics)
    np.testing.assert_array_equal(original, measured)
    assert original_history == measured_history
    assert diagnostics["stopping"] == "gradient_tolerance"
    assert diagnostics["projected_gradient_norm"] < 1e-12
    assert measured_history[-1] < 1e-24
    diagnostics = {}
    descend(lambda z: jnp.sum((z - 0.0002) ** 2), point, diagnostics=diagnostics)
    assert diagnostics["stopping"] == "backtracking_exhausted"
    assert diagnostics["gradient_norm"] > diagnostics["gradient_tolerance"]


@pytest.mark.parametrize("grid_api_available", (False, True))
def test_checklist_covers_missing_apis_and_hidden_physics_without_changing_failures(monkeypatch, grid_api_available):
    from veros.integration import PreparedIntegrator

    if not grid_api_available:
        monkeypatch.setattr(PreparedIntegrator, "with_vertical_grid", None)
    results = [
        dict(demo=name, status="smoke_failed", checks=[dict(name="scientific failure", passed=False)]) for name in CASES
    ]
    rows = checklist(results)
    assert {row["case"] for row in rows} == set(CASES)
    assert all(row["failed_checks"] == ["scientific failure"] for row in rows)
    geometry = next(row for row in rows if row["case"] == "geometry_seasonal")
    assert ("with_vertical_grid" not in geometry["missing_capabilities"]) == grid_api_available
    assert len(geometry["hidden_blockers"]) == 3
    assert checklist([])[0]["status"] == "unmeasured"


def test_checklist_cli_matches_metadata_by_case_name(monkeypatch, tmp_path):
    from benchmarks.ad_demos import baseline

    results = [
        dict(demo="estimation_trajectory", status="smoke_failed", metrics=dict(optimizer="estimation")),
        dict(demo="sensitivity_local", status="smoke_passed", metrics=dict(optimizer="sensitivity")),
    ]
    (tmp_path / "smoke").mkdir()
    (tmp_path / "smoke/summary.json").write_text(json.dumps(dict(results=results)))
    monkeypatch.setattr(baseline, "configure", lambda: None)
    monkeypatch.setattr(baseline, "geometry_settings", lambda setup, physics: dict(setup=setup, physics=physics))
    monkeypatch.setattr(sys, "argv", ["baseline", "--lane", "checklist", "--output", str(tmp_path)])
    assert baseline.main() == 1
    rows = {row["case"]: row for row in json.loads((tmp_path / "dependency-checklist.json").read_text())["cases"]}
    assert rows["estimation_trajectory"]["optimizer"] == "estimation"
    assert rows["sensitivity_local"]["optimizer"] == "sensitivity"
    assert rows["calibration_local"]["optimizer"] is None


def test_guard_preserves_incremental_failures_on_timeout(tmp_path):
    pytest.importorskip("psutil")
    destination = tmp_path / "partial.json"
    program = (
        "import json, pathlib, sys, time; "
        "pathlib.Path(sys.argv[1]).write_text(json.dumps({'status':'running','checks':[{'passed':False}]})); "
        "time.sleep(30)"
    )
    result = guarded(
        [sys.executable, "-c", program, str(destination)], destination, timeout=1, memory_mib=1000, reserve_mib=0
    )
    assert result["status"] == "resource_stop"
    assert result["stop_reason"] == "timeout"
    assert result["checks"] == [dict(passed=False)]
    assert result["resource_budget"]["sampled_peak_process_tree_mib"] > 0


def test_guard_cannot_reuse_stale_success(tmp_path):
    pytest.importorskip("psutil")
    destination = tmp_path / "stale.json"
    destination.write_text(json.dumps(dict(status="measured", checks=[dict(passed=True)])))
    result = guarded(
        [sys.executable, "-c", "raise SystemExit(1)"], destination, timeout=5, memory_mib=1000, reserve_mib=0
    )
    assert result["status"] == "error"
    assert "checks" not in result


def test_asset_fingerprint_changes_with_contents(tmp_path):
    asset = tmp_path / "forcing.nc"
    asset.write_bytes(b"first")
    before = file_hash(asset)
    asset.write_bytes(b"second")
    assert file_hash(asset) != before


def test_source_snapshot_matches_reported_fingerprints(tmp_path):
    import hashlib
    import zipfile

    provenance = collect(dict(setup="acc"), source_directory=tmp_path)
    with zipfile.ZipFile(provenance["source_snapshot"]) as archive:
        assert set(archive.namelist()) == set(provenance["source_sha256"])
        for name in archive.namelist():
            assert hashlib.sha256(archive.read(name)).hexdigest() == provenance["source_sha256"][name]


@pytest.mark.parametrize("products", [("checkpoint", "tangent", "finite_difference"), ("finite_difference",)])
@pytest.mark.usefixtures("jax_backend")
def test_profile_products_on_an_understood_stable_recurrence(monkeypatch, products):
    from collections import namedtuple
    from types import SimpleNamespace
    import jax
    import jax.numpy as jnp
    from veros.integration import IntegrationState
    from benchmarks.ad_demos.baseline import profile
    from benchmarks.ad_demos import research_ocean

    jax.config.update("jax_enable_x64", True)
    Variables = namedtuple("Variables", "x time Nsqr maskW tau")

    class Prepared:
        def __init__(self):
            self._compiled_step = jax.jit(self.numerical_step)

        @staticmethod
        def numerical_step(carry, parameters):
            vs = carry.variables
            return carry._replace(
                variables=vs._replace(x=parameters["gain"] * vs.x + parameters["forcing"], time=vs.time + 1)
            )

        def step(self, carry, *, parameters):
            return self._compiled_step(carry, parameters), {}

        def advance(self, carry, *, n_steps, parameters, **kwargs):
            for _ in range(n_steps):
                carry = self._compiled_step(carry, parameters)
            return carry, {}

        @staticmethod
        def validate_parameters(parameters):
            return parameters

        @staticmethod
        def check_status(carry):
            assert int(carry.failure_code) == 0

    class Ocean:
        dt = 86400.0
        heat_index, amoc_index = 0, 1

        def __init__(self, *args):
            self.initial = IntegrationState(
                Variables(
                    jnp.array(1.0, dtype="float64"),
                    jnp.array(0.0, dtype="float64"),
                    jnp.ones((5, 5, 2, 3)),
                    jnp.ones((5, 5, 2), bool),
                    jnp.array(0, dtype="int32"),
                ),
                {},
                jnp.array(0, dtype="int32"),
                jnp.array(-1, dtype="int32"),
            )
            self.prepared = Prepared()
            self.sim = SimpleNamespace(state=SimpleNamespace(settings=dict(nx=1, ny=1, nz=2)))

        def controls(self, full):
            return self.initial._replace(variables=self.initial.variables._replace(x=1 + full[0])), {
                "gain": 0.8 + 0.01 * full[8],
                "forcing": full[2] + 0.2 * full[4] + 0.5 * full[9],
            }

        @staticmethod
        def observe(carry):
            return jnp.stack((carry.variables.x, carry.variables.x**2))

    monkeypatch.setattr(research_ocean, "ResearchOcean", Ocean)
    report = {}
    config = dict(
        steps=7,
        spinup_steps=0,
        objective="heat",
        products=products,
        control_family="joint",
        neutral_policy="default",
        fd_epsilons=[1e-3, 1e-4],
    )
    profile(config, report, lambda: None)
    assert all(item["passed"] for item in report["checks"]), report["checks"]
    np.testing.assert_allclose(report["metrics"]["forward_value"], 0.8**7, rtol=1e-12)
    if "checkpoint" in products:
        assert report["metrics"]["checkpoint"]["reverse_steps"] == 7
        assert report["metrics"]["checkpoint"]["peak_ram_checkpoints"] <= 4
