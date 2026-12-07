"""Cheap scientific diagnoses must retain failed checks and evidence lineage."""

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from benchmarks.ad_demos.triage import (
    closure_relaxations,
    derivative_frontier,
    inventory,
    long_experiment_history,
    recorded_worker_cost,
    phase_drift,
    verify_continuation,
    verify_statistical_exclusion,
    verify_statistical_continuation,
)


@pytest.mark.parametrize("verified", [True, False])
def test_observation_inventory_requires_verified_completion_and_retains_target_failure(tmp_path, monkeypatch, verified):
    from benchmarks.ad_demos import observation_evidence, triage
    from benchmarks.ad_demos.matrix import CASES

    monkeypatch.setattr(triage, "CASES", {"observation_statistics": CASES["observation_statistics"]})
    directory = tmp_path / "optimization-continuation"
    parent = directory / "statistics-observation/result.json"
    parent.parent.mkdir(parents=True)
    original = dict(
        demo="observation_statistics",
        status="error",
        config=dict(setup="adjusted_basin", mode="study"),
        checks=[dict(name="future-transport variance reduced by 20%", passed=False)],
    )
    parent.write_text(json.dumps(original))
    child = directory / "statistics-observation-ensemble-completion/result.json"
    child.parent.mkdir()
    child.write_text(
        json.dumps(
            dict(
                original,
                status="failed",
                completed_case=True,
                parents=[dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest())],
            )
        )
    )
    monkeypatch.setattr(
        observation_evidence, "verify_observation_completion", lambda *args: dict(valid=verified, evidence=[])
    )
    (row,) = inventory(tmp_path)["cases"]
    assert row["original_checks_complete"] == verified
    assert row["outcome"] == ("checks_failed" if verified else "incomplete")
    assert row["failed_checks"] == ["future-transport variance reduced by 20%"]


def test_observation_completion_does_not_accept_a_running_report(tmp_path):
    from benchmarks.ad_demos.observation_evidence import verify_observation_completion

    path = tmp_path / "result.json"
    path.write_text(json.dumps(dict(completed_case=False, status="running")))
    proof = verify_observation_completion(tmp_path, path)
    assert not proof["valid"]
    assert proof["reason"] == "Ensemble is incomplete"


@pytest.mark.parametrize("status", ("running", "passed"))
def test_geometry_inventory_retains_gpu_resource_stop_without_accepting_a_pilot(tmp_path, monkeypatch, status):
    from benchmarks.ad_demos import triage
    from benchmarks.ad_demos.matrix import CASES

    monkeypatch.setattr(triage, "CASES", {"geometry_equilibrium": CASES["geometry_equilibrium"]})
    directory = tmp_path / "optimization-continuation"
    result = directory / "geometry-equilibrium-gpu-current/result.json"
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps(dict(status=status, completed_case=False, checks=[])))
    guard = directory / "global-geometry-equilibrium-gpu-current-guard.json"
    guard.write_text(json.dumps(dict(status="resource_stop", stop_reason="timeout")))
    (row,) = inventory(tmp_path)["cases"]
    (attempt,) = row["attempts"]
    assert row["outcome"] == "unverified_configuration"
    assert attempt["producer_status"] == status
    assert attempt["guard_status"] == "resource_stop" and attempt["stop_reason"] == "timeout"
    assert attempt["guard_evidence"]["sha256"] == hashlib.sha256(guard.read_bytes()).hexdigest()


def test_long_experiment_history_preserves_failures_and_incomplete_formats(tmp_path):
    directory = tmp_path / "optimization-m1/derivative-path"
    directory.mkdir(parents=True)
    failed = dict(
        status="completed",
        config=dict(steps=3600, device="gpu"),
        arithmetic_variant="donor flux",
        terminal_products=dict(
            heat=dict(jvp=1.0, finite_differences=[dict(epsilon=1e-5, value=2.0, passed=True)]),
            amoc=dict(jvp=2.0, finite_differences=[dict(epsilon=e, value=2.0) for e in (1e-5, 1e-6)]),
        ),
    )
    path = directory / "long-donor.json"
    path.write_text(json.dumps(failed))
    (directory / "long-stopped.json").write_text(json.dumps(dict(status="resource_stop", config=dict(steps=3600))))
    (directory / "long-short.json").write_text(json.dumps(dict(status="completed", config=dict(steps=7))))
    history = long_experiment_history(tmp_path)
    assert len(history["experiments"]) == 2
    row = history["experiments"][0]
    assert row["status"] == "completed"
    assert row["products"]["heat"]["matches"] == 0
    assert row["products"]["amoc"]["matches"] == 2
    assert row["evidence"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert history["experiments"][1]["products"] == {}
    assert history["experiments"][1]["status"] == "resource_stop"


def test_worker_cost_counts_thin_guard_failures_and_deduplicates_copied_budgets(tmp_path):
    directory = tmp_path / "optimization-continuation"
    directory.mkdir()
    for name, seconds, rich, log in (
        ("original", 10, True, False),
        ("copy", 10, True, True),
        ("stopped", 20, False, True),
        ("summary", 999, False, False),
    ):
        item = dict(status="resource_stop", resource_budget=dict(seconds=seconds, timeout_seconds=seconds))
        if rich:
            item["provenance"] = dict(name=name)
        (directory / (name + ".json")).write_text(json.dumps(item))
        if log:
            (directory / (name + ".log")).write_text("worker output")
    result = recorded_worker_cost(tmp_path)
    assert result["recorded_worker_hours"] == 30 / 3600
    assert len(result["workers"]) == 2
    assert sum(len(row["copies"]) for row in result["workers"].values()) == 1


def test_derivative_frontier_retains_recovery_and_distinguishes_outputs():
    rows = [
        dict(
            step=step,
            heat_jvp=1,
            amoc_jvp=2,
            finite_differences=[dict(epsilon=e, heat=heat, amoc=2) for e in (1e-4, 1e-5)],
        )
        for step, heat in [(1, 1), (7, 1.1), (30, 1)]
    ]
    result = derivative_frontier(rows)["features"]
    assert result["heat"]["first_sampled_failure"] == 7
    assert result["heat"]["preceding_sample"] == 1
    assert result["heat"]["rows"][-1]["matches"] == 2
    assert result["amoc"]["first_sampled_failure"] is None


def test_phase_drift_removes_fixed_seasonal_signal():
    rows = [
        dict(step=step, heat_value=step // 360 + seasonal, amoc_value=2 * (step // 360) + seasonal)
        for step, seasonal in [(0, 100), (120, -100), (360, 100), (480, -100)]
    ]
    result = phase_drift(rows, start=0)
    assert [row["heat"] for row in result["pairs"]] == [1, 1]
    assert [row["amoc"] for row in result["pairs"]] == [2, 2]


@pytest.mark.parametrize(
    "status,passed,setup,outcome",
    [
        ("passed", True, "adjusted_basin", "all_checks_passed"),
        ("failed", False, "adjusted_basin", "checks_failed"),
        ("resource_stop", True, "adjusted_basin", "incomplete"),
        ("passed", True, "global_4deg", "incomplete"),
    ],
)
def test_statistics_inventory_preserves_scope_and_incomplete_runs(
    tmp_path, monkeypatch, status, passed, setup, outcome
):
    import benchmarks.ad_demos.triage as triage
    from benchmarks.ad_demos.matrix import CASES

    monkeypatch.setattr(triage, "CASES", {"sensitivity_statistics": CASES["sensitivity_statistics"]})
    path = tmp_path / "optimization-continuation/statistics-sensitivity/result.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            dict(
                demo="sensitivity_statistics",
                config=dict(setup=setup, mode="study"),
                status=status,
                checks=[dict(name="audit", passed=passed)],
            )
        )
    )
    result = inventory(tmp_path)
    assert result["counts"] == {outcome: 1}
    assert result["cases"][0]["failed_checks"] == ([] if passed else ["audit"])


@pytest.mark.parametrize(
    "changed_parent,failed_check,changed_source",
    [(False, False, False), (True, False, False), (False, True, False), (False, False, True)],
)
def test_continuation_requires_unchanged_parent_and_passing_checks(
    tmp_path, changed_parent, failed_check, changed_source
):
    parent = tmp_path / "parent.json"
    provenance = dict(source_sha256={"model.py": "source-hash"})
    parent.write_text(json.dumps(dict(status="resource_stop", provenance=provenance)))
    reference = dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
    stage = tmp_path / "stage.json"
    stage.write_text(
        json.dumps(
            dict(
                status="passed",
                parent_report=reference,
                provenance=dict(source_sha256={"model.py": "different"}) if changed_source else provenance,
                checks=[dict(passed=not failed_check)],
            )
        )
    )
    if changed_parent:
        parent.write_text(parent.read_text() + "\n")
    assert verify_continuation(tmp_path, "parent.json", ["stage.json"])["valid"] == (
        not changed_parent and not failed_check and not changed_source
    )


@pytest.mark.parametrize(
    "damage",
    [
        None,
        "parent",
        "physics",
        "runtime",
        "budget",
        "gate",
        "archive",
        "final",
        "prefix",
        "scope",
        "missing_budget",
        "checkpoint_valid",
        "checkpoint_hash",
        "checkpoint_history",
        "checkpoint_reused_check",
        "checkpoint_gradient",
        "checkpoint_verification",
        "checkpoint_pilot_scope",
        "checkpoint_pilot_runtime",
    ],
)
def test_statistical_continuation_requires_original_program_budgets_and_final_gates(tmp_path, monkeypatch, damage):
    import benchmarks.ad_demos.triage as triage
    from benchmarks.ad_demos.matrix import CASES

    repository = Path(__file__).resolve().parents[1]
    contents = {
        "veros/model.py": b"coefficient = 1\n",
        "benchmarks/ad_demos/common.py": (repository / "benchmarks/ad_demos/common.py").read_bytes(),
        "benchmarks/ad_demos/research.py": (repository / "benchmarks/ad_demos/research.py").read_bytes(),
        "benchmarks/ad_demos/finite_response.py": (repository / "benchmarks/ad_demos/finite_response.py").read_bytes(),
        "benchmarks/ad_demos/inverse.py": (repository / "benchmarks/ad_demos/inverse.py").read_bytes(),
    }

    def provenance(label, entries):
        path = tmp_path / (label + ".zip")
        with zipfile.ZipFile(path, "w") as archive:
            for name, raw in entries.items():
                archive.writestr(name, raw)
        return dict(
            source_snapshot=str(path),
            source_sha256={name: hashlib.sha256(raw).hexdigest() for name, raw in entries.items()},
            versions=dict(jax="recorded"),
            runtime=dict(device="cpu"),
            native_extensions=dict(tdma="recorded"),
        )

    parent = tmp_path / "optimization-continuation/statistics-perturbation/result.json"
    child = tmp_path / "optimization-continuation/statistics-perturbation-resume/result.json"
    parent.parent.mkdir(parents=True)
    child.parent.mkdir(parents=True)
    config = dict(setup="adjusted_basin", mode="study", physics="fixed")
    if damage == "scope":
        config["setup"] = "global_4deg"
    metrics = dict(
        model_settings=dict(nx=8, ny=10, nz=4, dt_tracer=21600),
        steps=14400,
        period_days=360,
        statistical_windows=16,
        burnin_years=20,
        climate_event_thresholds=[1.0],
        controls=["heat", "salt"],
    )
    checkpoint_case = damage is not None and damage.startswith("checkpoint_")
    parent_checks = [dict(name="parent baseline", passed=True)]
    if checkpoint_case:
        parent_checks = [dict(name=f"parent audit {index}", passed=True) for index in range(32)]
        for index in (12, 27):
            parent_checks[index] = dict(name="finite statistical gradient", passed=True, detail=[1.0, 2.0])
    original = dict(
        demo="perturbation_statistics",
        status="resource_stop",
        config=config,
        metrics=metrics,
        checks=parent_checks,
        provenance=provenance("parent", contents),
    )
    parent.write_text(json.dumps(original))
    copied = dict(contents)
    if damage == "physics":
        copied["veros/model.py"] = b"coefficient = 2\n"
    if damage == "gate":
        copied["benchmarks/ad_demos/research.py"] = copied["benchmarks/ad_demos/research.py"].replace(
            b"target = 0.9 * baseline", b"target = 0.8 * baseline"
        )
    required = {
        "warm-event probability improves",
        "ten-percent overturning target",
        "minimum-cost stationarity",
        "constraint complementarity",
        "applied heat redistribution budget",
        "applied salinity redistribution budget",
    } | {
        label + " " + name
        for label in ("heat_controls", "minimum_cost_controls")
        for name in (
            "full-state residual",
            "stable adjusted branch",
            "resolved stability estimate",
            "adjustment sensitivity residual",
        )
    }
    names = sorted(required) + [f"other {i}" for i in range(67 - len(parent_checks) - len(required))]
    # A completed scientific failure must remain a failed case, even with valid lineage.
    checks = json.loads(json.dumps(parent_checks)) + [
        dict(name=name, passed=name != "ten-percent overturning target") for name in names
    ]
    continued = dict(
        demo="perturbation_statistics",
        status="failed",
        completed_case=True,
        config=config,
        metrics=dict(metrics),
        checks=checks,
        provenance=provenance("child", copied),
        parent_report=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    )
    if damage == "parent":
        continued["parent_report"]["sha256"] = "changed"
    if damage == "runtime":
        continued["provenance"]["runtime"]["device"] = "gpu"
    if damage == "budget":
        continued["metrics"]["steps"] = 1
    if damage == "missing_budget":
        del continued["metrics"]["steps"]
    if damage == "archive":
        with zipfile.ZipFile(continued["provenance"]["source_snapshot"], "a") as archive:
            archive.writestr("extra.py", "unexpected source")
    if damage == "final":
        next(
            check
            for check in continued["checks"]
            if check["name"] == "minimum_cost_controls adjustment sensitivity residual"
        )["name"] = "missing final audit"
    if damage == "prefix":
        continued["checks"][0]["name"] = "different baseline"
    if checkpoint_case:

        def save_link(name, value):
            path = tmp_path / (name + ".json")
            path.write_text(json.dumps(value))
            return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

        saved = dict(stage="accepted", iteration=2, controls=[0.1, 0.2], loss=0.8, history=[1.0, 0.9])
        checkpoint = dict(
            original,
            metrics=dict(metrics, perturbation_checkpoints=dict(event=saved)),
            parent_report=continued["parent_report"],
        )
        continued["checkpoint_report"] = save_link("checkpoint", checkpoint)
        continued["handoff_report"] = save_link(
            "handoff",
            dict(
                status="intentional_checkpoint_handoff",
                checkpoint_report=continued["checkpoint_report"],
                event_checkpoint=saved,
            ),
        )
        pilot = dict(
            status="passed",
            parent_report=continued["parent_report"],
            provenance=original["provenance"],
            config=config,
            expected_vjp_gradient=[1.0, 2.0],
            gradient=[1.0, 3.0 if damage == "checkpoint_gradient" else 2.0],
        )
        if damage == "checkpoint_pilot_scope":
            pilot["config"] = dict(config, setup="global_4deg")
        if damage == "checkpoint_pilot_runtime":
            pilot["provenance"] = dict(original["provenance"], runtime=dict(device="gpu"))
        continued["derivative_pilot"] = save_link("pilot", pilot)
        continued["derivative_verification"] = save_link(
            "verification",
            dict(
                status="passed",
                pytest_exit_code=1 if damage == "checkpoint_verification" else 0,
                provenance=continued["provenance"],
            ),
        )
        continued["event_checkpoint_reuse"] = dict(checkpoint=saved, remaining_iterations=6)
        continued["metrics"]["climate_event_history"] = [1.0, 0.7 if damage == "checkpoint_history" else 0.9, 0.8]
        continued["reused_check_indices"] = list(range(17)) + list(range(26, 32))
        if damage == "checkpoint_hash":
            continued["checkpoint_report"]["sha256"] = "changed"
        if damage == "checkpoint_reused_check":
            continued["checks"][12]["detail"] = [1.0, 3.0]
    child.write_text(json.dumps(continued))
    expected_valid = damage in (None, "checkpoint_valid")
    assert (
        verify_statistical_continuation(tmp_path, parent.relative_to(tmp_path), child.relative_to(tmp_path))["valid"]
        == expected_valid
    )
    monkeypatch.setattr(triage, "CASES", {"perturbation_statistics": CASES["perturbation_statistics"]})
    assert inventory(tmp_path)["counts"] == {"checks_failed" if expected_valid else "incomplete": 1}


def test_closure_relaxations_distinguish_shared_and_positive_transport():
    tracers = np.array([0.0, 1.0, 0.0, 1.0]).reshape(1, 2, 1, 1, 2)
    targets = np.array([1.0, -1.0, -1.0, 1.0]).reshape(tracers.shape)
    result = closure_relaxations(tracers, targets, np.ones((1, 1, 2)), np.ones(2))
    assert result["shared_positive"] == pytest.approx(1)
    assert result["shared_signed"] == pytest.approx(1)
    assert result["independent_positive"] == pytest.approx(0.5)
    assert result["independent_signed_flux"] < 1e-28
    upgradient = -np.broadcast_to([1.0, -1.0], tracers.shape)
    result = closure_relaxations(tracers, upgradient, np.ones((1, 1, 2)), np.ones(2))
    assert result["shared_positive"] == pytest.approx(1)
    assert result["shared_signed"] < 1e-28


@pytest.mark.parametrize("damage", [None, "source", "proof", "threshold", "parent"])
def test_statistical_exclusion_requires_bound_source_and_final_case_lineage(tmp_path, damage):
    root = tmp_path / "optimization-continuation"
    root.mkdir()
    sources = {"veros/model.py": "original"}

    def save(name, value):
        path = root / name
        path.write_text(json.dumps(value))
        return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    case = save(
        "case.json",
        dict(
            provenance=dict(source_sha256={"veros/model.py": "changed"} if damage == "source" else sources),
            checks=[dict(name="future-transport variance reduced by 20%", passed=False)],
        ),
    )
    bound = save(
        "statistics-information-bound.json",
        dict(
            status="measured",
            checks=[dict(passed=True)],
            metrics=dict(target_excluded=True),
            provenance=dict(source_sha256=sources),
        ),
    )
    proof = save(
        "statistics-information-bound-verification.json",
        dict(
            status="failed" if damage == "proof" else "passed",
            original_target_excluded=True,
            maximum_variance_reduction=0.3 if damage == "threshold" else 0.175,
            required_model_source_sha256=sources,
            parent_reports=[case, bound],
        ),
    )
    save(
        "statistics-observation-exclusion-verified.json",
        dict(
            status="investigated_scientific_exclusion",
            case="observation_statistics",
            parent_report=dict(case, sha256="changed") if damage == "parent" else case,
            bound_report=bound,
            verification_report=proof,
        ),
    )
    assert verify_statistical_exclusion(tmp_path, case)["valid"] == (damage is None)
