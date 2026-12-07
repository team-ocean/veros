"""Validate staged finite geometry reports and their numerical evidence."""

import ast
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np


def verify_local_geometry(root, relative):
    """Bind the complete local program to its retained prefix and native checks."""
    result = dict(valid=False, evidence=[])

    def read(path, digest=None):
        path = Path(path)
        contents = path.read_bytes()
        actual = hashlib.sha256(contents).hexdigest()
        if digest is not None and actual != digest:
            raise ValueError("Geometry evidence changed: " + str(path))
        result["evidence"].append(dict(path=str(path), sha256=actual))
        return json.loads(contents)

    def linked(record):
        return read(record["path"], record["sha256"])

    def archive(report):
        provenance = report["provenance"]
        with zipfile.ZipFile(provenance["source_snapshot"]) as source:
            for name, digest in provenance["source_sha256"].items():
                if hashlib.sha256(source.read(name)).hexdigest() != digest:
                    raise ValueError("Geometry source archive changed: " + name)
        path = Path(provenance["source_snapshot"])
        result["evidence"].append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        return provenance["source_sha256"]

    def program(report, name):
        with zipfile.ZipFile(report["provenance"]["source_snapshot"]) as source:
            return ast.parse(source.read("benchmarks/ad_demos/" + name + ".py"))

    def function(module, name):
        return next(node for node in ast.walk(module) if isinstance(node, ast.FunctionDef) and node.name == name)

    def response_contract(report):
        module = program(report, "responses")
        cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "Response")
        audit = function(cls, "audit")
        local = ast.dump(audit.body[0], include_attributes=False)
        cls.body.remove(audit)
        return ast.dump(cls, include_attributes=False), local

    def accuracy_contract(report):
        accuracy = function(program(report, "research"), "accuracy")
        accuracy.body = [
            node
            for node in accuracy.body
            if not (isinstance(node, ast.Import) and any(alias.name == "jax" for alias in node.names))
            and not (isinstance(node, ast.If) and "state.failure_code" in ast.unparse(node.test))
        ]
        return ast.dump(accuracy, include_attributes=False)

    try:
        report = read(Path(root) / relative)
        if report["demo"] != "geometry_local" or not report.get("completed_case"):
            raise ValueError("The local geometry program has not completed")
        parent = linked(report["parent"])
        guard = linked(report["parent_guard"])
        retained = linked(report["retained_parent"])
        memory = linked(report["memory_verification"])
        stages = linked(report["design_stage_verification"])
        producer = report["producer"]
        if hashlib.sha256(Path(producer["path"]).read_bytes()).hexdigest() != producer["sha256"]:
            raise ValueError("Geometry producer changed")
        if guard["status"] != "resource_stop" or guard["stop_reason"] != "process_memory_limit":
            raise ValueError("The retained geometry attempt has no terminal guard")
        if retained["status"] != "error" or "admissible depth bounds" not in retained["error"]:
            raise ValueError("The retained validation attempt has the wrong termination")
        checks = report["checks"]
        expected = [item["name"] for item in retained["checks"]] + [
            "vertical-grid optimization improves accuracy",
            "forward/reverse primal",
            "forward/reverse directional derivative",
            "finite gradient",
            "finite-difference plateau",
            "Taylor remainder",
            "bounded bathymetric exchange improves",
            "admissible depth-design norm",
        ]
        scientific = {"vertical-grid optimization improves accuracy", "bounded bathymetric exchange improves"}
        if not (
            report["retained_prefix_count"] == 25
            and len(retained["checks"]) == 25
            and retained["checks"][:16] == parent["checks"][:16]
            and checks[:25] == retained["checks"]
            and [item["name"] for item in checks] == expected
            and all(item["passed"] for item in checks if item["name"] not in scientific)
            and report["status"] == ("passed" if all(item["passed"] for item in checks) else "failed")
        ):
            raise ValueError("Geometry report lacks the exact complete check program")
        for item, count in ((memory, 2), (stages, 3)):
            calls = [phase for phase in item["phases"] if phase["when"] == "call"]
            if not (
                item["status"] == "passed"
                and item["pytest_exit_code"] == 0
                and len(calls) == count
                and all(phase["outcome"] == "passed" for phase in calls)
            ):
                raise ValueError("Geometry execution regressions did not pass")
        sources = archive(report)
        for item in (parent, retained, memory, stages):
            archive(item)
        for name, digest in parent["provenance"]["source_sha256"].items():
            if name.startswith("veros/") or name in (
                "benchmarks/ad_demos/research_ocean.py",
                "benchmarks/ad_demos/geometry_setup.py",
                "benchmarks/ad_demos/finite_response.py",
                "benchmarks/ad_demos/inverse.py",
                "benchmarks/ad_demos/common.py",
                "benchmarks/ad_demos/grid_reference.py",
            ):
                if sources[name] != digest or retained["provenance"]["source_sha256"][name] != digest:
                    raise ValueError("Retained geometry physics or inverse program changed: " + name)
        if response_contract(report) != response_contract(parent) or accuracy_contract(report) != accuracy_contract(
            retained
        ):
            raise ValueError("Retained response or admissible-point grid objective changed")
        for name in ("benchmarks/ad_demos/geometry_response.py", "benchmarks/ad_demos/geometry_reference.py"):
            if sources[name] != memory["provenance"]["source_sha256"][name]:
                raise ValueError("Native reference regression source differs")
        if (
            sources["benchmarks/ad_demos/research.py"]
            != stages["provenance"]["source_sha256"]["benchmarks/ad_demos/research.py"]
        ):
            raise ValueError("Geometry design-stage regression source differs")

        def config(value):
            return {key: val for key, val in value["config"].items() if key != "artifact_directory"}

        for item in (parent, retained):
            if config(report) != config(item) or report["provenance"]["runtime"] != item["provenance"]["runtime"]:
                raise ValueError("Retained geometry configuration or runtime differs")
            if report["provenance"]["native_extensions"] != item["provenance"]["native_extensions"]:
                raise ValueError("Retained native extensions differ")
        if report["config"]["setup"] != "global_4deg" or report["config"]["mode"] != "study":
            raise ValueError("Local geometry was not evaluated on its declared global study configuration")
        metrics = report["metrics"]
        for key, value in retained["metrics"].items():
            if key != "gradient_audits" and metrics[key] != value:
                raise ValueError("Retained geometry metric changed: " + key)
        audits = metrics["gradient_audits"]
        if len(audits) != 3 or audits[:2] != retained["metrics"]["gradient_audits"]:
            raise ValueError("Retained geometry derivative audits changed")
        for item in checks:
            if item["name"] in ("forward/reverse primal", "forward/reverse directional derivative"):
                detail = item["detail"]
                rtol = 1e-10 if item["name"] == "forward/reverse primal" else 1e-5
                if not (
                    detail["rtol"] == rtol
                    and detail["atol"] == 1e-9
                    and np.isfinite(detail["actual"]).all()
                    and np.allclose(detail["actual"], detail["expected"], rtol=rtol, atol=1e-9)
                ):
                    raise ValueError("Geometry product comparison fails its original tolerance")
        reuse = report["grid_audit_reuse"]
        if not (
            reuse["retained_audit"] == audits[1]
            and reuse["retained_checks"] == checks[20:25]
            and abs(reuse["canonical_value"] - audits[1]["value"]) < 1e-12
            and report["fresh_grid_gradient_verified"]
        ):
            raise ValueError("Retained grid audit has no matching fresh canonical value")
        first = next(
            event
            for event in report["descent_progress"]
            if event["objective"] == "grid" and event["stage"] == "gradient" and event["iteration"] == 0
        )
        if (
            abs(first["loss"] - audits[1]["value"]) >= 1e-12
            or abs(first["gradient"][0] - audits[1]["derivative"]) >= 1e-10
        ):
            raise ValueError("The fresh grid gradient differs from the retained audit")
        for audit in audits:
            samples = audit["samples"]
            epsilon = np.asarray([row["epsilon"] for row in samples])
            plus = np.asarray([row["plus"] for row in samples])
            minus = np.asarray([row["minus"] for row in samples])
            derivative, value = audit["derivative"], audit["value"]
            if not np.isfinite(np.r_[plus, minus, epsilon, derivative, value]).all() or np.any(epsilon <= 0):
                raise ValueError("Geometry derivative samples are invalid")
            differences = (plus - minus) / (2 * epsilon)
            if np.count_nonzero(np.isclose(differences, derivative, rtol=2e-3, atol=1e-8)) < 2:
                raise ValueError("Geometry finite-difference plateau is unresolved")
            remainder = abs(plus - value - epsilon * derivative)
            orders = [
                np.log(a / b) / np.log(ea / eb)
                for a, b, ea, eb in zip(remainder[:-1], remainder[1:], epsilon[:-1], epsilon[1:])
                if a > 1e-13 and b > 1e-13
            ]
            if not (any(1.7 < order < 2.3 for order in orders) or max(remainder) <= 1e-9 * max(1, abs(value))):
                raise ValueError("Geometry Taylor convergence is unresolved")
        for name, label in (
            ("grid_accuracy_history", "vertical-grid optimization improves accuracy"),
            ("exchange_design_history", "bounded bathymetric exchange improves"),
        ):
            history = metrics[name]
            item = next(check for check in checks if check["name"] == label)
            if (
                not np.isfinite(history).all()
                or item["detail"] != history
                or item["passed"] != (history[-1] < history[0])
            ):
                raise ValueError("Geometry design improvement does not match its measured history")
        if np.linalg.norm(metrics["depth_design_controls"]) > 1 + 1e-9:
            raise ValueError("Depth-design norm exceeds its original bound")
        result.update(
            valid=True, scope="Complete staged local global-grid geometry program on its recorded source versions."
        )
    except (
        KeyError,
        IndexError,
        StopIteration,
        OSError,
        ValueError,
        TypeError,
        SyntaxError,
        zipfile.BadZipFile,
    ) as error:
        result["reason"] = str(error)
    return result
