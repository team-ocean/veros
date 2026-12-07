"""Verify the recorded-source statistical observation ensemble and its failed target."""

import ast
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.stats import chi2


def verify_observation_completion(root, relative):
    """Reconstruct selection, controls and uncertainty from the original raw evidence."""
    result = dict(valid=False, evidence=[])

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def contents(path, digest=None):
        path = Path(path)
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        require(digest is None or actual == digest, "Observation evidence changed: " + str(path))
        result["evidence"].append(dict(path=str(path), sha256=actual))
        return raw

    def linked(record):
        return json.loads(contents(record["path"], record["sha256"]))

    def arrays(record):
        contents(record["path"], record["sha256"])
        with np.load(record["path"]) as data:
            return {name: data[name] for name in data.files}

    def config(report):
        return {key: value for key, value in report["config"].items() if key != "artifact_directory"}

    def producer(report, guard_name):
        record = report["producer"]
        contents(record["path"], record["sha256"])
        guard = json.loads(contents(Path(record["path"]).parent / guard_name))
        require("status" not in guard and "resource_budget" in guard, "Worker has no successful terminal guard")

    try:
        root = Path(root)
        report = json.loads(contents(root / relative))
        require(report["completed_case"] and report["status"] in ("passed", "failed"), "Ensemble is incomplete")
        parent, plan, profile = [linked(record) for record in report["parents"]]
        parent_record, plan_record, profile_record = report["parents"]
        require(
            Path(parent_record["path"]).resolve()
            == (root / "optimization-continuation/statistics-observation/result.json").resolve(),
            "Completion is not bound to the original stopped case",
        )
        require(
            plan["parents"][0] == profile["parents"][0] == parent_record
            and profile["parents"][1] == plan_record
            and plan["status"] == profile["status"] == "passed",
            "The control plan and replay have different parents",
        )
        bound = linked(plan["parents"][1])
        planned, completed = arrays(plan["arrays"]), arrays(report["complete_ensemble"])
        producer(report, "statistics-observation-ensemble-completion-guard.json")
        producer(profile, "statistics-observation-ensemble-profile-thresholds-guard.json")
        producer(plan, "statistics-observation-ensemble-plan-guard.json")
        require(
            report["demo"] == parent["demo"] == "observation_statistics"
            and config(report) == config(parent) == config(profile)
            and config(parent)["setup"] == "adjusted_basin"
            and config(parent)["mode"] == "study"
            and config(parent)["physics"] == "fixed",
            "The original statistical observation configuration changed",
        )
        provenance = parent["provenance"]
        manifest = provenance["source_sha256"]
        require(bool(manifest), "Original numerical sources are missing")
        require(
            report["provenance"]["source_sha256"] == profile["source_sha256"] == manifest
            and report["provenance"]["native_extensions"]
            == profile["native_extensions"]
            == provenance["native_extensions"],
            "The replay or completion uses different numerical sources",
        )
        programs, covariance_programs = [], []
        for item in (parent, report, bound):
            path = item["provenance"]["source_snapshot"]
            contents(path)
            with zipfile.ZipFile(path) as archive:
                source_manifest = item["provenance"]["source_sha256"]
                require(set(archive.namelist()) == set(source_manifest), "Source archive manifest differs")
                for name, digest in source_manifest.items():
                    require(
                        hashlib.sha256(archive.read(name)).hexdigest() == digest, "Archived source changed: " + name
                    )
                programs.append(ast.parse(archive.read("benchmarks/ad_demos/research.py")))
                covariance_programs.append(ast.parse(archive.read("benchmarks/ad_demos/inverse.py")))
        contents(profile["frozen_source_archive"]["path"], profile["frozen_source_archive"]["sha256"])
        require(
            Path(profile["frozen_source_archive"]["path"]).resolve() == Path(provenance["source_snapshot"]).resolve(),
            "The replay archive differs from the original source archive",
        )
        for name, digest in {**manifest, **provenance["native_extensions"]}.items():
            contents(Path(profile["frozen_source_directory"]) / name, digest)
        for name in ("jax", "jaxlib", "numpy", "scipy", "mpi4jax"):
            require(
                report["provenance"]["versions"][name]
                == profile["versions"][name]
                == bound["provenance"]["versions"][name]
                == provenance["versions"][name],
                "The archived-source runtime changed: " + name,
            )
        require(
            report["provenance"]["runtime"] == bound["provenance"]["runtime"] == provenance["runtime"]
            and report["provenance"]["python"] == profile["python"] == provenance["python"]
            and bound["provenance"]["native_extensions"] == provenance["native_extensions"],
            "The native runtime or Python version changed",
        )
        for name, digest in manifest.items():
            if (
                name.startswith("veros/")
                or name.startswith("benchmarks/ad_demos/")
                and name
                not in (
                    "benchmarks/ad_demos/research.py",
                    "benchmarks/ad_demos/inverse.py",
                    "benchmarks/ad_demos/tracer_reference.py",
                )
            ):
                require(
                    bound["provenance"]["source_sha256"].get(name) == digest, "Derivative bound uses different physics"
                )
        for name, trees in (
            ("mean_feature", programs),
            ("control_indices", programs),
            ("observation_design", programs),
            ("observation_covariance", covariance_programs),
        ):
            definitions = [
                next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
                for tree in trees
            ]
            if name == "observation_design":
                for function in definitions:
                    boundary = next(
                        index
                        for index, node in enumerate(function.body)
                        if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == "samples" for target in node.targets)
                    )
                    function.body = function.body[: boundary + 1]
            require(
                len({ast.dump(function, include_attributes=False) for function in definitions}) == 1,
                "Derivative, selection or posterior program changed: " + name,
            )
        require(
            len(parent["checks"]) == report["retained_original_checks"] == 20
            and report["checks"][:20] == parent["checks"]
            and len(report["checks"]) == 21
            and report["original_target_failure_retained"] is True,
            "The original check prefix was changed or truncated",
        )
        matrix = np.asarray(bound["metrics"]["full_moment_jacobian"])[bound["metrics"]["candidate_rows"]]
        gradient = np.asarray(bound["checks"][0]["detail"]["expected"])
        require(matrix.shape == (48, 5) and gradient.shape == (5,), "Derivative evidence has the wrong shape")
        require(np.isfinite(matrix).all() and np.isfinite(gradient).all(), "Nonfinite derivative evidence")
        selected, covariance = [], np.eye(5)
        variances = [float(gradient @ covariance @ gradient)]
        for _ in range(12):
            candidates = []
            for index in range(48):
                rows = matrix[selected + [index]]
                candidates.append(np.linalg.inv(np.eye(5) + rows.T @ rows) if index not in selected else None)
            reductions = [
                variances[-1] - gradient @ candidate @ gradient if candidate is not None else -np.inf
                for candidate in candidates
            ]
            index = int(np.argmax(reductions))
            selected.append(index)
            covariance = candidates[index]
            variances.append(float(gradient @ covariance @ gradient))
        controls = 0.01 * np.random.default_rng(27).normal(size=(64, 5)) @ np.linalg.cholesky(covariance).T
        full = np.zeros((64, 16))
        full[:, [2, 4, 6, 8, 9]] = controls
        bounds = 1e-4 * variances[-1] * chi2.ppf([0.025, 0.975], 63) / 63
        expected = dict(
            controls=controls,
            full_controls=full,
            covariance=covariance,
            target_gradient=gradient,
            selected=selected,
            variances=variances,
            confidence_bounds=bounds,
        )
        for name, value in expected.items():
            require(np.shape(planned[name]) == np.shape(value), "Planned array shape differs: " + name)
            np.testing.assert_allclose(planned[name], value, rtol=1e-12, atol=1e-14)
            if name in completed:
                require(np.shape(completed[name]) == np.shape(value), "Completed array shape differs: " + name)
                np.testing.assert_allclose(completed[name], value, rtol=1e-12, atol=1e-14)
        for name in ("statistics", "predictions", "controls", "full_controls", "covariance", "confidence_bounds"):
            require(name in completed and np.isfinite(completed[name]).all(), "Incomplete or nonfinite ensemble arrays")
        statistics = completed["statistics"]
        require(statistics.shape == (64, 3, 20), "The ensemble must contain all 64 climates and 60 statistics")
        require(completed["predictions"].shape == (64,), "Prediction sample count differs")
        target = next(
            check for check in parent["checks"] if check["name"] == "future-transport variance reduced by 20%"
        )
        np.testing.assert_allclose(target["detail"], variances, rtol=1e-12, atol=1e-14)
        require(
            not target["passed"] and not (variances[0] > 1e-10 and variances[-1] < 0.8 * variances[0]),
            "The unchanged 20% target failure was lost",
        )
        original_rows = parent["forward_evaluations"]
        require(
            len(original_rows) == 25 and report["forward_evaluations"][:25] == original_rows,
            "The original forward evaluation prefix changed",
        )
        posterior = [row for row in original_rows if row["seed"] == 71 and row["doubled"]]
        require(len(posterior) == 9, "The retained posterior prefix is incomplete")
        np.testing.assert_array_equal(statistics[:9], [row["statistics"] for row in posterior])
        np.testing.assert_array_equal(planned["retained_statistics"], statistics[:9])
        np.testing.assert_array_equal(planned["retained_predictions"], statistics[:9, 0, 19])
        evaluations = profile["evaluations"]
        require(
            len(evaluations) == 2
            and [item["index"] for item in evaluations] == [0, 9]
            and all(item["status"] == "completed" for item in evaluations)
            and evaluations[0]["prefix_replay_passed"]
            and evaluations[0]["exact"]
            and evaluations[0]["maximum_difference"] == 0,
            "The archived-source replay is unresolved",
        )
        np.testing.assert_array_equal(evaluations[0]["statistics"], statistics[0])
        np.testing.assert_array_equal(evaluations[1]["statistics"], statistics[9])
        records, rows = report["new_ensemble_records"], report["forward_evaluations"]
        require(
            report["completed_ensemble_samples"] == 64 and len(rows) == 80 and len(records) == 55,
            "Missing or duplicated ensemble samples",
        )
        require(
            [item["index"] for item in records] == list(range(9, 64))
            and [item["forward_row"] for item in records] == list(range(25, 80))
            and [item["reused_profile"] for item in records] == [True] + [False] * 54,
            "The new sample mapping is inconsistent",
        )
        posterior.extend(rows[item["forward_row"]] for item in records)
        template = {key: value for key, value in posterior[0].items() if key not in ("statistics", "full_controls")}
        require(
            template
            == dict(
                seed=71,
                doubled=True,
                realized=False,
                thresholds=parent["metrics"]["climate_event_thresholds"],
                window_steps=1440,
                burnin_steps=28800,
                n_windows=32,
            ),
            "The original climate thresholds or windows differ",
        )
        for index, row in enumerate(posterior):
            require(
                {key: value for key, value in row.items() if key not in ("statistics", "full_controls")} == template,
                "Ensemble phase, seed, thresholds or windows changed",
            )
            np.testing.assert_allclose(row["full_controls"], full[index], rtol=1e-12, atol=1e-14)
            np.testing.assert_array_equal(row["statistics"], statistics[index])
        np.testing.assert_array_equal(completed["predictions"], statistics[:, 0, 19])
        variance = float(np.var(statistics[:, 0, 19], ddof=1))
        final = report["checks"][-1]
        require(final["name"] == "nonlinear future-transport ensemble variance", "The final original check is absent")
        np.testing.assert_allclose(final["detail"]["empirical"], variance, rtol=1e-12, atol=0)
        np.testing.assert_allclose(final["detail"]["confidence_bounds"], bounds, rtol=1e-12, atol=0)
        require(final["passed"] == bool(bounds[0] <= variance <= bounds[1]), "The ensemble outcome was changed")
        metrics = report["metrics"]
        for name, value in parent["metrics"].items():
            require(name in metrics and metrics[name] == value, "Original case metadata changed: " + name)
        for name, value in dict(
            selected_T_S_indices=selected,
            measurement_costs=list(range(1, 13)),
            target_gradient=gradient,
            future_transport_variance=variances,
            posterior_control_covariance=covariance,
            nonlinear_ensemble_controls=controls,
            singular_values=np.linalg.svd(matrix, compute_uv=False),
        ).items():
            np.testing.assert_allclose(metrics[name], value, rtol=1e-12, atol=1e-14)
        require(
            metrics["nonlinear_ensemble_seed"] == 27 and metrics["correlated_errors"] is False,
            "The posterior seed or measurement error model changed",
        )
        require(
            report["status"] == ("passed" if all(check["passed"] for check in report["checks"]) else "failed"),
            "Recorded status disagrees with the original checks",
        )
        result.update(
            valid=True,
            empirical_variance=variance,
            confidence_bounds=bounds.tolist(),
            failed_checks=[check["name"] for check in report["checks"] if not check["passed"]],
            samples=64,
            completion_guard_succeeded=True,
            inherited_parent_stop_metadata={key: report[key] for key in ("returncode", "stop_reason") if key in report},
            scope="Original archived-source fixed-mixing basin; no current-source or global claim",
        )
    except (
        KeyError,
        IndexError,
        TypeError,
        OSError,
        ValueError,
        AssertionError,
        StopIteration,
        SyntaxError,
        zipfile.BadZipFile,
    ) as error:
        result["reason"] = str(error)
    return result
