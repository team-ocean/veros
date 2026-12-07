"""Validate aligned periodic statistical references and their independent climates."""

import ast
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.special import expit


def verify_aligned_reference(root, relative):
    """Check the fine target, native gates, physical faces, and retained source chain."""
    result = dict(valid=False, evidence=[])

    def read(path, digest=None):
        path = Path(path)
        contents = path.read_bytes()
        actual = hashlib.sha256(contents).hexdigest()
        if digest is not None and actual != digest:
            raise ValueError("Statistical reference evidence changed: " + str(path))
        result["evidence"].append(dict(path=str(path), sha256=actual))
        return contents

    def linked(record):
        return read(record["path"], record["sha256"])

    def snapshot(record):
        linked(record)
        with np.load(record["path"]) as data:
            return {name: data[name] for name in data.files}

    try:
        report = json.loads(read(Path(root) / relative))
        if not (report["status"] == "passed" and report["reference_completed"]):
            raise ValueError("The corrected statistical reference has not completed")
        producer = report["producer"]
        linked(producer)
        guard = json.loads(
            read(Path(producer["path"]).parent / "closure-statistics-aligned-reference-baseline-current-guard.json")
        )
        if "status" in guard or "resource_budget" not in guard:
            raise ValueError("The statistical reference has no successful terminal guard")
        parent = json.loads(linked(report["parent"]))
        if not (parent["status"] == "passed" and parent["stability_verified"]):
            raise ValueError("The reused dominant spectrum is unresolved")
        historical_state = snapshot(parent["state_snapshot"])["state"]
        historical_pairs = snapshot(parent["eigenpair_snapshot"])
        config = report["config"]
        if not (config["setup"] == "adjusted_basin" and config["mode"] == "study" and config["physics"] == "fixed"):
            raise ValueError("The reference is outside its declared stable-basin scope")
        metadata = report["metrics"]["refined_reference"]
        dataset = snapshot(dict(path=metadata["dataset"], sha256=metadata["sha256"]))
        coarse, fine = metadata["coarse_shape"], metadata["fine_shape"]
        if fine != [2 * size for size in coarse] or metadata["native_fine_settings"]["enable_partial_cells"]:
            raise ValueError("The reference has different refinement or physical settings")
        errors = []
        for axis in ("x", "y"):
            parent_faces, child_faces = dataset["coarse_" + axis + "u"], dataset["fine_" + axis + "u"]
            widths, child_widths = dataset["coarse_d" + axis + "t"], dataset["fine_d" + axis + "t"]
            if not all(np.isfinite(value).all() for value in (parent_faces, child_faces, widths, child_widths)):
                raise ValueError("Reference horizontal coordinates are nonfinite")
            if np.min(widths) <= 0 or np.min(child_widths) <= 0 or child_faces.size != 2 * parent_faces.size:
                raise ValueError("Reference horizontal refinement is invalid")
            errors.append(
                max(
                    np.max(abs(child_faces[1::2] - parent_faces)),
                    abs(child_faces[0] - child_widths[0] - parent_faces[0] + widths[0]),
                    abs(child_faces[0] - metadata["native_fine_settings"][axis + "_origin"]),
                )
                / max(np.max(abs(widths)), 1)
            )
        if max(errors) > 1e-10 or not 0 <= metadata["projection_inventory_relative_error"] < 1e-11:
            raise ValueError("Reference physical alignment or conservative projection is unresolved")
        if not 0 <= metadata["projection_horizontal_relative_error"] < 1e-10:
            raise ValueError("Native reference horizontal alignment is unresolved")
        with zipfile.ZipFile(report["provenance"]["source_snapshot"]) as archive:
            for name, digest in report["provenance"]["source_sha256"].items():
                if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                    raise ValueError("Statistical reference source archive changed: " + name)
            original = ast.parse(archive.read("benchmarks/ad_demos/statistical_reference.py"))
            original_function = next(
                node
                for node in original.body
                if isinstance(node, ast.FunctionDef) and node.name == "periodic_reference"
            )
            current_ocean = ast.parse(archive.read("benchmarks/ad_demos/research_ocean.py"))
        with zipfile.ZipFile(parent["provenance"]["source_snapshot"]) as archive:
            for name, digest in parent["provenance"]["source_sha256"].items():
                if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                    raise ValueError("Historical spectrum source archive changed: " + name)
            historical_ocean = ast.parse(archive.read("benchmarks/ad_demos/research_ocean.py"))
        advance = next(
            node for node in ast.walk(current_ocean) if isinstance(node, ast.FunctionDef) and node.name == "advance"
        )
        status_checks = [
            node
            for node in advance.body
            if isinstance(node, ast.Expr) and ast.unparse(node) == "self.prepared.check_status(carry)"
        ]
        if len(status_checks) != 1:
            raise ValueError("Research source compatibility is unresolved")
        advance.body.remove(status_checks[0])
        if ast.dump(historical_ocean, include_attributes=False) != ast.dump(current_ocean, include_attributes=False):
            raise ValueError("Research ocean numerical expressions changed")
        sources, old_sources = report["provenance"]["source_sha256"], parent["provenance"]["source_sha256"]
        changed = {name for name in old_sources if name.startswith("veros/") and sources.get(name) != old_sources[name]}
        allowed = {
            "veros/backend.py",
            "veros/adjustment.py",
            "veros/routines.py",
            "veros/wet_geometry.py",
            "veros/statistics.py",
            "veros/integration.py",
            "veros/core/density/gsw.py",
        }
        if changed != set(report["physical_source_changes"]) or not changed <= allowed:
            raise ValueError("Historical spectrum has additional physical source changes")
        density_identity = json.loads(linked(report["density_identity"]))
        density_verification = json.loads(linked(report["density_primitive_verification"]))
        if not (
            density_identity["exact_polynomial_identity"]
            and density_identity["native_source"]["sha256"] == old_sources["veros/core/density/gsw.py"]
            and density_verification["status"] == "passed"
            and density_verification["pytest_exit_code"] == 0
            and density_verification["provenance"]["source_sha256"]["veros/core/density/gsw.py"]
            == sources["veros/core/density/gsw.py"]
            and all(
                sources[name] == old_sources[name]
                for name in ("benchmarks/ad_demos/adjusted_basin.py", "benchmarks/ad_demos/grid_reference.py")
            )
        ):
            raise ValueError("Density arithmetic or native reference construction compatibility is unresolved")
        instrumented = ast.parse(linked(report["forward_instrumentation"]["snapshot"]))

        class StripProgress(ast.NodeTransformer):
            def visit_Expr(self, node):
                if (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "_reference_progress"
                ):
                    return None
                return self.generic_visit(node)

        instrumented = StripProgress().visit(instrumented)
        if ast.dump(original_function, include_attributes=False) != ast.dump(
            instrumented.body[0], include_attributes=False
        ):
            raise ValueError("Forward-climate instrumentation changes the numerical program")
        audit = metadata["adjusted_responses"][0]
        required = ("residual", "spectral_radius", "stability_residual", "sensitivity_residual")
        if not (
            audit["response"] == "statistics"
            and audit["heldout"]
            and np.isfinite([audit[name] for name in required]).all()
            and audit["residual"] < 1e-7
            and audit["spectral_radius"] < 1
            and audit["stability_residual"] < min(1e-5, 1 - audit["spectral_radius"])
            and audit["sensitivity_residual"] < 1e-5
            and audit["method"] == "invariant_periodic"
            and audit["phase_samples"] == 12
            and audit["n_windows"] == 32
            and audit["burnin_steps"] == 20 * audit["window_steps"]
            and 12 * audit["sample_stride"] == audit["window_steps"]
            and audit["independent_seeds"] == [47, 48, 49, 50]
            and audit["window_steps"] * metadata["native_fine_settings"]["dt_tracer"] == 360 * 86400
            and np.max(abs(historical_pairs["values"])) == audit["spectral_radius"]
        ):
            raise ValueError("Fine native diagnostics or declared statistical budgets are unresolved")
        providers = report["provider_audits"]
        if not (providers and all(item["status"] == "verified" and len(item["holdouts"]) == 2 for item in providers)):
            raise ValueError("The supplied fine spectrum lacks native operator holdouts")
        if any(not 0 <= item["relative_error"] < 1e-8 for provider in providers for item in provider["holdouts"]):
            raise ValueError("A native fine operator holdout failed")
        target = snapshot(report["target_snapshot"])
        values, thresholds = target["target"], target["thresholds"]
        baseline = snapshot(report["baseline_root"]["snapshot"])
        baseline_residual = np.max(abs(baseline["mapped_state"] - baseline["state"]))
        if not baseline_residual < 0.1 * report["baseline_root"]["state_tolerance"]:
            raise ValueError("The baseline event-threshold root is unresolved")
        np.testing.assert_allclose(
            thresholds,
            baseline["observations"][0] + 2 * np.sqrt(np.maximum(baseline["observations"][1], 1)),
            rtol=1e-12,
            atol=1e-12,
        )
        roots, reconstructed = [], []
        if len(report["fine_state_relaxations"]) != 2:
            raise ValueError("Independent fine initial states are missing")
        for item in report["fine_state_relaxations"]:
            data = snapshot(item["snapshot"])
            residual = np.max(abs(data["mapped_state"] - data["state"]))
            if not (
                residual == item["residual"]
                and residual < item["original_gate"] <= 1.000001e-10
                and hashlib.sha256(data["initial_state"].tobytes()).hexdigest() == item["initial_state_sha256"]
                and hashlib.sha256(data["inputs"].tobytes()).hexdigest() == item["input_sha256"]
                and item["residual_history"][0] > 1e-3
                and data["state"].shape == historical_state.shape == (historical_pairs["vectors"].shape[0],)
                and np.max(abs(data["state"] - historical_state)) == item["distance_from_comparison_state"]
            ):
                raise ValueError("A fresh full-state fine relaxation is unresolved")
            samples = data["observations"]
            mean = np.mean(samples, axis=0)
            reconstructed.append(
                np.stack((mean, np.mean((samples - mean) ** 2, axis=0), np.mean(expit(samples - thresholds), axis=0)))
            )
            roots.append(data)
        if np.array_equal(roots[0]["initial_state"], roots[1]["initial_state"]):
            raise ValueError("Changed-start reference reused the same initial coordinates")
        np.testing.assert_allclose(reconstructed[0], values, rtol=1e-12, atol=1e-12)
        start_error = np.max(abs(reconstructed[0] - reconstructed[1]))
        if not (audit["starting_state_passed"] and start_error <= 1e-4 and audit["starting_state_error"] <= 1e-4):
            raise ValueError("Fine changed-start agreement fails")
        ensembles = np.asarray(audit["independent_forward_statistics"])
        if ensembles.shape != (4,) + values.shape or not np.isfinite(ensembles).all():
            raise ValueError("Four independent fine climates are missing or nonfinite")
        standard_error = np.std(ensembles, axis=0, ddof=1) / 2
        np.testing.assert_allclose(standard_error, audit["standard_error"], rtol=1e-12, atol=1e-15)
        if not (
            audit["independent_statistics_passed"]
            and np.all(abs(np.mean(ensembles, axis=0) - values) <= 3 * standard_error + 1e-4)
        ):
            raise ValueError("Independent fine climates disagree with the periodic target")
        if len(report["forward_climates"]) != 4 or any(
            item["status"] != "complete" for item in report["forward_climates"]
        ):
            raise ValueError("A fine forward climate is incomplete")
        for index, item in enumerate(report["forward_climates"]):
            if item["index"] != index or not np.array_equal(np.asarray(item["statistics"]), ensembles[index]):
                raise ValueError("Forward-climate progress and final statistics disagree")
        result.update(
            valid=True,
            horizontal_face_relative_error=float(max(errors)),
            scope="Aligned fine statistical target with native residual/holdout/eigenpair/sensitivity gates, four independent climates and changed-start verification; conditional historical dominant-spectrum reuse, not a fresh dominant search or complete closure case.",
        )
    except (
        KeyError,
        IndexError,
        StopIteration,
        OSError,
        ValueError,
        TypeError,
        SyntaxError,
        AssertionError,
        zipfile.BadZipFile,
    ) as error:
        result["reason"] = str(error)
    return result
