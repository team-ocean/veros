"""Check complete statistical closure programs against their raw numerical evidence."""

import ast
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from .statistical_evidence import verify_aligned_reference


def verify_aligned_closure(root, relative):
    """Require the complete original case, aligned fine target, and coarse ensembles."""
    result = dict(valid=False, evidence=[])

    def read(path, digest=None):
        path = Path(path)
        contents = path.read_bytes()
        actual = hashlib.sha256(contents).hexdigest()
        if digest is not None and actual != digest:
            raise ValueError("Statistical closure evidence changed: " + str(path))
        result["evidence"].append(dict(path=str(path), sha256=actual))
        return json.loads(contents)

    def linked(record):
        return read(record["path"], record["sha256"])

    def arrays(record):
        path = Path(record["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("Statistical closure array evidence changed: " + str(path))
        result["evidence"].append(dict(path=str(path), sha256=record["sha256"]))
        with np.load(path) as data:
            return {name: data[name] for name in data.files}

    def archive(report):
        provenance = report["provenance"]
        with zipfile.ZipFile(provenance["source_snapshot"]) as source:
            for name, digest in provenance["source_sha256"].items():
                if hashlib.sha256(source.read(name)).hexdigest() != digest:
                    raise ValueError("Statistical closure source archive changed: " + name)
            return ast.parse(source.read("benchmarks/ad_demos/research.py"))

    try:
        report = read(Path(root) / relative)
        reference = linked(report["parent"])
        original = read(Path(root) / "optimization-continuation/statistics-closure/result.json")
        reference_proof = verify_aligned_reference(root, report["parent"]["path"])
        if not reference_proof["valid"]:
            raise ValueError("The aligned fine statistical reference is unresolved")
        result["reference_validation"] = reference_proof
        result["evidence"].extend(reference_proof["evidence"])
        producer = report["producer"]
        if hashlib.sha256(Path(producer["path"]).read_bytes()).hexdigest() != producer["sha256"]:
            raise ValueError("The statistical closure producer changed")
        guard = read(Path(producer["path"]).parent / "closure-statistics-aligned-case-current-guard.json")
        if "status" in guard or "resource_budget" not in guard:
            raise ValueError("The statistical closure case has no successful terminal guard")

        def config(item):
            return {key: value for key, value in item["config"].items() if key != "artifact_directory"}

        checks, metrics = report["checks"], report["metrics"]
        scientific = {
            "reference-tendency fit reduced by 90%",
            "withheld reference tendencies improve",
            "tendency-trained closure transfers to circulation",
        }
        if not (
            report["demo"] == original["demo"] == "closure_statistics"
            and report["completed_case"]
            and len(checks) == 41
            and config(report) == config(reference) == config(original)
            and [item["name"] for item in checks] == [item["name"] for item in original["checks"]]
            and all(item["passed"] for item in checks if item["name"] not in scientific)
            and report["status"] == ("passed" if all(item["passed"] for item in checks) else "failed")
            and metrics["grid_shape"] == original["metrics"]["grid_shape"]
            and metrics["steps"] == original["metrics"]["steps"]
        ):
            raise ValueError("Corrected statistical closure lacks its complete original numerical program")
        current_program, original_program = archive(report), archive(original)
        archive(reference)
        for name, digest in reference["provenance"]["source_sha256"].items():
            if name.startswith("veros/") or name in (
                "benchmarks/ad_demos/research.py",
                "benchmarks/ad_demos/research_ocean.py",
                "benchmarks/ad_demos/adjusted_basin.py",
                "benchmarks/ad_demos/responses.py",
                "benchmarks/ad_demos/tracer_reference.py",
                "benchmarks/ad_demos/statistical_reference.py",
                "benchmarks/ad_demos/grid_reference.py",
                "benchmarks/ad_demos/finite_response.py",
                "benchmarks/ad_demos/common.py",
                "benchmarks/ad_demos/inverse.py",
            ):
                if report["provenance"]["source_sha256"].get(name) != digest:
                    raise ValueError("Fine reference and complete case use different numerical sources: " + name)

        def scientific_predicates(module):
            function = next(
                node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "closure_training"
            )
            return {
                node.args[0].value: ast.dump(node.args[1], include_attributes=False)
                for node in ast.walk(function)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "checks"
                and node.func.attr == "require"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in scientific
            }

        if scientific_predicates(current_program) != scientific_predicates(original_program):
            raise ValueError("Statistical closure scientific criteria changed")
        metadata, previous_metadata = metrics["refined_reference"], reference["metrics"]["refined_reference"]
        current_data = arrays(dict(path=metadata["dataset"], sha256=metadata["sha256"]))
        previous_data = arrays(dict(path=previous_metadata["dataset"], sha256=previous_metadata["sha256"]))
        if set(current_data) != set(previous_data) or any(
            not np.array_equal(current_data[name], previous_data[name]) for name in current_data
        ):
            raise ValueError("The cached fine target has different reference dataset arrays")
        if metadata["native_fine_settings"] != previous_metadata["native_fine_settings"]:
            raise ValueError("The cached fine target has different native settings")
        from .triage import verify_reference_horizontal_geometry

        geometry = verify_reference_horizontal_geometry(report)
        result["geometry"] = geometry
        if not geometry["valid"]:
            raise ValueError("The complete statistical case has unresolved physical reference alignment")
        target_data = arrays(reference["target_snapshot"])
        target, thresholds = target_data["target"], target_data["thresholds"]
        reuse = report["fine_reference_reuses"]
        if not (
            len(reuse) == 1
            and reuse[0]["parent"] == report["parent"]
            and reuse[0]["target"] == reference["target_snapshot"]
            and reuse[0]["exact_dataset_arrays"]
            and reuse[0]["same_native_settings"]
            and np.array_equal(np.asarray(reuse[0]["thresholds"]), thresholds)
            and np.array_equal(np.asarray(metrics["climate_event_thresholds"]), thresholds)
        ):
            raise ValueError("Fine statistical target reuse is not bound to matching thresholds and inputs")
        rollout = metrics["closure_rollout"]
        baseline, learned, scale = (np.asarray(rollout[name]) for name in ("baseline", "learned", "scale"))
        if not np.array_equal(np.asarray(rollout["reference"]), target):
            raise ValueError("Circulation transfer uses a different fine target")
        np.testing.assert_array_equal(scale, np.maximum(abs(target - baseline), 1e-3))
        before, after = (float(np.mean(((value - target) / scale) ** 2)) for value in (baseline, learned))
        transfer = next(item for item in checks if item["name"] == "tendency-trained closure transfers to circulation")
        np.testing.assert_allclose(transfer["detail"], [before, after], rtol=1e-12, atol=1e-12)
        if transfer["passed"] != (after < 0.5 * before):
            raise ValueError("Statistical circulation transfer does not satisfy its original scientific criterion")
        solver, fit = metrics["closure_optimizer"], np.asarray(metrics["tendency_weights"])
        if not (
            solver["converged"]
            and solver["gradient_tolerance"] == 1e-7
            and solver["gradient_norm"] <= 1e-7
            and np.isfinite(fit).all()
        ):
            raise ValueError("Statistical tendency optimization has not converged at its original tolerance")
        gradient_audits = metrics["gradient_audits"]
        if len(gradient_audits) != 1 or gradient_audits[0]["point"] != [0.0, 0.0]:
            raise ValueError("The tendency derivative audit has the wrong point or scope")
        training_audit = gradient_audits[0]
        samples = training_audit["samples"]
        epsilon = np.asarray([item["epsilon"] for item in samples])
        plus, minus = (np.asarray([item[key] for item in samples]) for key in ("plus", "minus"))
        derivative, value = training_audit["derivative"], training_audit["value"]
        if not np.isfinite(np.r_[epsilon, plus, minus, derivative, value]).all() or np.any(epsilon <= 0):
            raise ValueError("The tendency derivative samples are invalid")
        if len(samples) < 5 or not np.array_equal(epsilon[:5], [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]):
            raise ValueError("The original tendency derivative scales are missing")
        differences = (plus - minus) / (2 * epsilon)
        if np.count_nonzero(np.isclose(differences, derivative, rtol=2e-3, atol=1e-8)) < 2:
            raise ValueError("The tendency finite-difference plateau is unresolved")
        remainder = abs(plus - value - epsilon * derivative)
        orders = [
            np.log(a / b) / np.log(ea / eb)
            for a, b, ea, eb in zip(remainder[:-1], remainder[1:], epsilon[:-1], epsilon[1:])
            if a > 1e-13 and b > 1e-13
        ]
        if not (any(1.7 < order < 2.3 for order in orders) or max(remainder) <= 1e-9 * max(1, abs(value))):
            raise ValueError("The tendency Taylor convergence is unresolved")
        history = metrics["tendency_training_history"]
        training = next(item for item in checks if item["name"] == "reference-tendency fit reduced by 90%")
        withheld = next(item for item in checks if item["name"] == "withheld reference tendencies improve")
        if not (
            np.isfinite(history).all()
            and training["detail"] == history
            and training["passed"] == (history[-1] < 0.1 * value)
            and np.isfinite(withheld["detail"]).all()
            and withheld["passed"] == (withheld["detail"][1] < 0.5 * withheld["detail"][0])
        ):
            raise ValueError("Tendency fit outcomes do not satisfy their original scientific criteria")
        audits = metrics["adjusted_state_audits"]
        for label in ("baseline", "tendency_weights"):
            item = next(row for row in audits if row["label"] == label)
            if not (
                item["residual"] < 1e-7
                and item["spectral_radius"] < 1
                and item["stability_residual"] < min(1e-5, 1 - item["spectral_radius"])
                and item["sensitivity_residual"] < 1e-5
            ):
                raise ValueError("A selected statistical closure branch has unresolved native gates")
        for item, previous in zip(checks, original["checks"]):
            detail = item["detail"]
            if isinstance(detail, dict) and {"actual", "expected", "rtol", "atol"} <= detail.keys():
                if detail["rtol"] != previous["detail"]["rtol"] or detail["atol"] != previous["detail"]["atol"]:
                    raise ValueError("A statistical closure product or budget tolerance changed")
                if not (
                    np.isfinite(detail["actual"]).all()
                    and np.allclose(detail["actual"], detail["expected"], rtol=detail["rtol"], atol=detail["atol"])
                ):
                    raise ValueError("A statistical closure product or budget comparison fails")
        for key, item in report["root_snapshots"].items():
            data = arrays(item["snapshot"])
            if not (
                hashlib.sha256(data["inputs"].tobytes()).hexdigest() == key
                and all(np.isfinite(data[name]).all() for name in ("state", "initial_state", "inputs", "observations"))
                and item["metadata"]["converged"]
                and item["metadata"]["residual"] < 1e-7
            ):
                raise ValueError("A retained native coarse root is unresolved")
        uncertainty = next(item["detail"] for item in checks if item["name"] == "finite positive uncertainty")
        drift = next(item["detail"] for item in checks if item["name"] == "split-window convergence")
        population = next(item["detail"] for item in checks if item["name"] == "effective sample size")
        independence = next(
            item["detail"] for item in checks if item["name"] == "invariant starting-state independence"
        )
        if not (
            np.isfinite(uncertainty).all()
            and np.all(np.asarray(uncertainty) == 0)
            and np.all(abs(np.asarray(drift)) <= 1e-5)
            and population["exact_periodic_population"]
            and population["phase_samples"] == 12
            and population["monte_carlo_error"] == 0
            and np.isfinite(independence["second"]).all()
            and np.max(abs(np.asarray(independence["first"]) - np.asarray(independence["second"]))) <= 1e-4
        ):
            raise ValueError("Periodic uncertainty, window or changed-start validation fails")
        forwards = report["forward_evaluations"]
        if len(forwards) != 20 or any(item["status"] != "complete" for item in forwards):
            raise ValueError("Independent coarse statistical validation is incomplete")
        period = round(360 * 86400 / metrics["model_settings"]["dt_tracer"])
        for item in forwards:
            if not (
                item["burnin_steps"] == 20 * period
                and item["window_steps"] == period
                and item["n_windows"] == (32 if item["doubled"] else 16)
                and not item["realized"]
                and np.array_equal(item["thresholds"], thresholds)
                and np.isfinite(item["statistics"]).all()
            ):
                raise ValueError("A coarse climate uses different thresholds or sampling budgets")
        initial_climates = np.asarray([item["statistics"] for item in forwards[:4]])
        if any(
            item["seed"] != index or item["doubled"] or item["controls"] != [0.0, 0.0]
            for index, item in enumerate(forwards[:4])
        ):
            raise ValueError("Coarse baseline climates have different seeds or controls")
        initial_check = next(item for item in checks if item["name"] == "independent climate statistics")
        provider = np.asarray(initial_check["detail"]["provider"])
        error = np.std(initial_climates, axis=0, ddof=1) / 2
        np.testing.assert_allclose(
            initial_check["detail"]["forward"], np.mean(initial_climates, axis=0), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(initial_check["detail"]["standard_error"], error, rtol=1e-12, atol=1e-15)
        if not np.all(abs(np.mean(initial_climates, axis=0) - provider) <= 3 * error + 1e-4):
            raise ValueError("Independent coarse baseline climate agreement fails")
        direction = np.arange(1, fit.size + 1, dtype=float)
        direction /= np.linalg.norm(direction)
        for index, epsilon in enumerate((0.1, 0.03)):
            differences = []
            for member, seed in enumerate(range(4, 8)):
                pair = forwards[4 + 8 * index + 2 * member : 6 + 8 * index + 2 * member]
                for sign, item in zip((1, -1), pair):
                    if item["seed"] != seed or not item["doubled"]:
                        raise ValueError("Statistical derivative forward seeds or windows changed")
                    np.testing.assert_allclose(
                        item["controls"], fit + sign * epsilon * direction, rtol=1e-12, atol=1e-12
                    )
                losses = [float(np.mean(((np.asarray(item["statistics"]) - target) / scale) ** 2)) for item in pair]
                differences.append((losses[0] - losses[1]) / (2 * epsilon))
            mean, se = float(np.mean(differences)), float(np.std(differences, ddof=1) / 2)
            confidence = next(item for item in checks if item["name"] == f"climate derivative confidence {epsilon}")
            np.testing.assert_allclose(
                [confidence["detail"]["derivative"], confidence["detail"]["standard_error"]],
                [mean, se],
                rtol=1e-8,
                atol=1e-10,
            )
            if not (abs(mean) > 3 * se + 1e-8 and abs(mean - confidence["detail"]["ad"]) <= 3 * se + 0.02 * abs(mean)):
                raise ValueError("Independent coarse statistical derivative confidence fails")
        result.update(
            valid=True,
            scope="Complete forty-one-check aligned statistical closure program on recorded stable-basin sources; scientific failures remain failures.",
        )
    except (
        KeyError,
        IndexError,
        StopIteration,
        OSError,
        ValueError,
        TypeError,
        AssertionError,
        SyntaxError,
        zipfile.BadZipFile,
    ) as error:
        result["reason"] = str(error)
    return result
