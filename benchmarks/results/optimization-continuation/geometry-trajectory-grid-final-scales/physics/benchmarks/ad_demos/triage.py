"""Audit preserved optimization evidence without repeating ocean integrations."""

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import zipfile

from .matrix import CASES


def read_evidence(root, relative):
    path = root / relative
    report = json.loads(path.read_text())
    return report, dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def verify_reference_horizontal_geometry(report):
    """Require saved physical face alignment independently of index budgets."""
    import numpy as np

    result = dict(valid=False, evidence=[])
    try:
        reference = report["metrics"]["refined_reference"]
        coarse, fine = report["metrics"]["model_settings"], reference["native_fine_settings"]
        path = Path(reference["dataset"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        result["evidence"].append(dict(path=str(path), sha256=digest))
        if digest != reference["sha256"]:
            raise ValueError("Reference dataset hash changed")
        if coarse["coord_degree"] != fine["coord_degree"]:
            raise ValueError("Reference coordinate systems differ")
        units = coarse["degtom"] if coarse["coord_degree"] else 1
        errors = []
        with np.load(path) as data:
            required = {prefix + "_" + axis for prefix in ("coarse", "fine") for axis in ("xu", "yu", "dxt", "dyt")}
            if not required <= set(data.files):
                raise ValueError("Reference dataset lacks physical boundary-face alignment evidence")
            for axis, dimension in (("x", "nx"), ("y", "ny")):
                parent, child = data["coarse_" + axis + "u"], data["fine_" + axis + "u"]
                width, fine_width = data["coarse_d" + axis + "t"] / units, data["fine_d" + axis + "t"] / units
                ratio = fine[dimension] // coarse[dimension]
                if ratio < 2 or fine[dimension] != ratio * coarse[dimension]:
                    raise ValueError("Reference face counts are not an integer refinement")
                if (
                    parent.shape != (coarse[dimension],)
                    or child.shape != (fine[dimension],)
                    or width.shape != parent.shape
                    or fine_width.shape != child.shape
                ):
                    raise ValueError("Reference face array shapes disagree with settings")
                if (
                    not all(np.all(np.isfinite(a)) for a in (parent, child, width, fine_width))
                    or np.min(width) <= 0
                    or np.min(fine_width) <= 0
                ):
                    raise ValueError("Reference horizontal metrics are not finite and positive")
                delta = child[ratio - 1 :: ratio] - parent
                west = child[0] - fine_width[0] - (parent[0] - width[0])
                origin = np.asarray([parent[0] - coarse[axis + "_origin"], child[0] - fine[axis + "_origin"]])
                if axis == "x" and coarse["coord_degree"]:
                    delta, west, origin = (
                        (delta + 180) % 360 - 180,
                        (west + 180) % 360 - 180,
                        (origin + 180) % 360 - 180,
                    )
                errors.append(
                    max(float(np.max(abs(delta))), abs(float(west)), float(np.max(abs(origin))))
                    / max(float(np.max(abs(width))), 1)
                )
        result["relative_error"] = max(errors)
        result["valid"] = bool(
            result["relative_error"] <= 1e-10
            and np.isfinite(reference["projection_horizontal_relative_error"])
            and 0 <= reference["projection_horizontal_relative_error"] <= 1e-10
        )
        if not result["valid"]:
            result["reason"] = "Reference physical faces are not aligned"
    except (KeyError, IndexError, OSError, ValueError, TypeError) as error:
        result["reason"] = str(error)
    return result


def verify_aligned_finite_closure(root, current, original):
    """Bind a corrected finite closure case to its original full program."""
    result = dict(valid=False, evidence=[])
    try:
        report, reference = read_evidence(root, current)
        parent, parent_reference = read_evidence(root, original)
        result["evidence"] = [reference, parent_reference]
        geometry = verify_reference_horizontal_geometry(report)
        result["geometry"] = geometry
        result["evidence"].extend(geometry["evidence"])
        scientific = {
            "reference-tendency fit reduced by 90%",
            "withheld reference tendencies improve",
            "tendency-trained closure transfers to circulation",
        }

        def config(item):
            return {key: value for key, value in item["config"].items() if key != "artifact_directory"}

        checks = report["checks"]
        if not (
            report["demo"] == parent["demo"]
            and report["demo"] in ("closure_local", "closure_trajectory")
            and config(report) == config(parent)
            and config(report)["mode"] == "study"
            and config(report)["setup"] == "adjusted_basin"
            and checks
            and [item["name"] for item in checks] == [item["name"] for item in parent["checks"]]
            and all(item["passed"] for item in checks if item["name"] not in scientific)
            and report["status"] == ("passed" if all(item["passed"] for item in checks) else "failed")
            and report["metrics"]["grid_shape"] == parent["metrics"]["grid_shape"]
            and report["metrics"]["steps"] == parent["metrics"]["steps"]
            and geometry["valid"]
        ):
            raise ValueError("Corrected closure lacks the original complete numerical program or aligned reference")
        provenance = report["provenance"]
        sources = provenance["source_sha256"]
        if not {"benchmarks/ad_demos/research.py", "benchmarks/ad_demos/tracer_reference.py"} <= sources.keys():
            raise ValueError("Corrected closure source provenance is incomplete")
        with zipfile.ZipFile(provenance["source_snapshot"]) as archive:
            if not all(hashlib.sha256(archive.read(name)).hexdigest() == digest for name, digest in sources.items()):
                raise ValueError("Corrected closure source archive changed")
        path = Path(provenance["source_snapshot"])
        result["evidence"].append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        result["valid"] = True
    except (KeyError, IndexError, OSError, ValueError, TypeError, zipfile.BadZipFile) as error:
        result["reason"] = str(error)
    return result


def verify_aligned_seasonal_closure(root, current):
    """Verify the complete seasonal program and its corrected native reference."""
    import numpy as np

    result = dict(valid=False, evidence=[])
    try:
        report, reference = read_evidence(root, current)
        template, template_reference = read_evidence(
            root, "optimization-continuation/closure-equilibrium-current/result.json"
        )
        result["evidence"] = [reference, template_reference]

        def require(condition, message):
            if not condition:
                raise ValueError(message)

        def bound(record):
            path = Path(record["path"])
            require(hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], "Bound artifact changed")
            result["evidence"].append(record)
            return path

        def config(item):
            return {key: value for key, value in item["config"].items() if key != "artifact_directory"}

        names = [item["name"] for item in template["checks"]]
        require(len(names) == 36 and template["completed_case"], "Complete program template is missing")
        names.insert(7, "twelve annual phases")
        checks = report["checks"]
        scientific = {
            "reference-tendency fit reduced by 90%",
            "withheld reference tendencies improve",
            "tendency-trained closure transfers to circulation",
        }
        require(
            report["demo"] == "closure_seasonal"
            and report.get("completed_case") is True
            and report["status"] == ("passed" if all(item["passed"] for item in checks) else "failed")
            and config(report) == config(template)
            and config(report)["setup"] == "adjusted_basin"
            and config(report)["mode"] == "study"
            and [item["name"] for item in checks] == names
            and all(item["passed"] for item in checks if item["name"] not in scientific),
            "Corrected seasonal closure lacks its complete original numerical program",
        )
        metrics = report["metrics"]
        coarse_settings = metrics["model_settings"]
        fine_settings = metrics["refined_reference"]["native_fine_settings"]
        require(
            metrics["grid_shape"] == [8, 10, 4]
            and [coarse_settings[key] for key in ("nx", "ny", "nz")] == [8, 10, 4]
            and [fine_settings[key] for key in ("nx", "ny", "nz")] == [16, 20, 8]
            and metrics["response"] == "seasonal"
            and metrics["period_days"] == 360
            and metrics["steps"] == template["metrics"]["steps"]
            and metrics["closure_optimizer"]["converged"]
            and metrics["closure_optimizer"]["gradient_tolerance"] == 1e-7
            and metrics["closure_optimizer"]["projected_gradient_norm"] <= 1e-7,
            "Seasonal configuration or closure convergence changed",
        )
        geometry = verify_reference_horizontal_geometry(report)
        result["geometry"] = geometry
        result["evidence"].extend(geometry["evidence"])
        require(geometry["valid"], "Seasonal reference physical faces are unresolved")
        provenance = report["provenance"]
        required_sources = {
            "veros/ocean_response.py",
            "veros/adjustment.py",
            "veros/integration.py",
            "benchmarks/ad_demos/research.py",
            "benchmarks/ad_demos/research_ocean.py",
            "benchmarks/ad_demos/tracer_reference.py",
        }
        require(required_sources <= provenance["source_sha256"].keys(), "Seasonal source provenance is incomplete")
        with zipfile.ZipFile(provenance["source_snapshot"]) as archive:
            require(
                set(archive.namelist()) == set(provenance["source_sha256"])
                and all(
                    hashlib.sha256(archive.read(name)).hexdigest() == digest
                    for name, digest in provenance["source_sha256"].items()
                ),
                "Seasonal source archive changed",
            )
        bound(report["producer"])
        provider = json.loads(bound(report["parent"]).read_text())
        require(
            required_sources <= provider["provenance"]["source_sha256"].keys(),
            "Native reference source provenance is incomplete",
        )
        require(
            provider["status"] == "passed"
            and provider["stability_verified"]
            and len(provider["independent_checks"]) == 4
            and provider["spectral_radius"] < 1
            and max(item["residual"] for item in provider["independent_checks"]) < 1e-5,
            "Corrected native annual-map stability is unresolved",
        )
        with np.load(bound(provider["eigenpair_snapshot"])) as data:
            values, vectors, images = data["values"], data["vectors"], data["images"]
            require(
                values.shape == (4,)
                and vectors.shape == images.shape == (76032, 4)
                and np.all(np.isfinite(values))
                and np.all(np.isfinite(vectors))
                and np.all(np.isfinite(images))
                and np.all(np.linalg.norm(vectors, axis=0) > 0)
                and np.allclose(
                    np.column_stack((values.real, values.imag)), provider["eigenvalues"], rtol=1e-12, atol=1e-14
                )
                and float(np.max(abs(values))) == provider["spectral_radius"],
                "Native annual-map eigenpair arrays changed",
            )
            represented = np.linalg.norm(images - vectors * values, axis=0) / np.linalg.norm(vectors, axis=0)
            require(
                np.all(represented < 1e-5)
                and np.allclose(represented, provider["represented_residuals"], rtol=1e-8, atol=1e-12),
                "Saved annual-map eigenpair residuals fail the original gate",
            )
        for key in ("versions", "runtime", "native_extensions"):
            require(provenance[key] == provider["provenance"][key], "Native reference runtime changed")
        for name, digest in provider["provenance"]["source_sha256"].items():
            if name.startswith("veros/") or name in (
                "benchmarks/ad_demos/research_ocean.py",
                "benchmarks/ad_demos/adjusted_basin.py",
                "benchmarks/ad_demos/tracer_reference.py",
                "benchmarks/ad_demos/grid_reference.py",
            ):
                require(provenance["source_sha256"][name] == digest, "Native reference physics changed")
        require(bool(report["provider_audits"]), "Fresh fine operator holdouts are missing")
        for audit in report["provider_audits"]:
            require(
                audit["status"] == "verified"
                and len(audit["holdouts"]) == 2
                and all(item["relative_error"] < 1e-8 for item in audit["holdouts"]),
                "Requested fine operator differs from its verified spectrum",
            )
        require(bool(report["fine_state_relaxations"]), "Independent fine adjustment is missing")
        for audit in report["fine_state_relaxations"]:
            with np.load(bound(audit["snapshot"])) as data:
                residual = float(np.max(abs(data["mapped_state"] - data["state"])))
                require(
                    data["state"].size == 76032
                    and data["initial_state"].shape == data["mapped_state"].shape == data["state"].shape
                    and data["inputs"].size == 405763
                    and hashlib.sha256(data["inputs"].tobytes()).hexdigest() == audit["input_sha256"]
                    and hashlib.sha256(data["initial_state"].tobytes()).hexdigest() == audit["initial_state_sha256"]
                    and np.isclose(audit["original_gate"], 1e-10, rtol=1e-12, atol=0)
                    and residual < audit["original_gate"]
                    and residual == audit["residual"]
                    and data["observations"].shape[0] == 12
                    and np.all(np.isfinite(data["observations"])),
                    "Independent fine state snapshot fails its original gate",
                )
        adjusted = metrics["refined_reference"]["adjusted_responses"]
        require(
            bool(adjusted)
            and all(item["response"] == "seasonal" and item["heldout"] for item in adjusted)
            and {item["label"] for item in metrics["adjusted_state_audits"]} >= {"baseline", "tendency_weights"},
            "Fine reference or selected coarse branch diagnostics are missing",
        )
        for audit in (*metrics["adjusted_state_audits"], *adjusted):
            require(
                np.all(
                    np.isfinite(
                        [
                            audit[key]
                            for key in ("residual", "spectral_radius", "stability_residual", "sensitivity_residual")
                        ]
                    )
                )
                and audit["residual"] < 1e-7
                and audit["spectral_radius"] < 1
                and audit["stability_residual"] < min(1e-5, 1 - audit["spectral_radius"])
                and audit["sensitivity_residual"] < 1e-5,
                "Adjusted state, stability or sensitivity gate failed",
            )
        require(len(metrics["gradient_audits"]) == 2, "Both original derivative audits are required")
        by_name = {item["name"]: item for item in checks}
        training = by_name["reference-tendency fit reduced by 90%"]
        require(
            training["passed"] == (training["detail"][-1] < 0.1 * metrics["gradient_audits"][0]["value"])
            and training["detail"] == metrics["tendency_training_history"],
            "Training-target outcome does not match its original criterion",
        )
        for name in ("withheld reference tendencies improve", "tendency-trained closure transfers to circulation"):
            check = by_name[name]
            before, after = check["detail"]
            require(
                check["passed"] == (after < 0.5 * before),
                "Scientific target outcome does not match its original criterion",
            )
        require(
            by_name["tendency-trained closure transfers to circulation"]["detail"][1]
            == metrics["reference_rollout_error"],
            "Circulation-transfer metric changed",
        )
        for audit in metrics["gradient_audits"]:
            samples, derivative = audit["samples"], audit["derivative"]
            epsilons = [sample["epsilon"] for sample in samples]
            require(epsilons[:5] == [1e-2, 3e-3, 1e-3, 3e-4, 1e-4], "Original derivative scales changed")
            differences = [(sample["plus"] - sample["minus"]) / (2 * sample["epsilon"]) for sample in samples]
            require(sum(np.isclose(differences, derivative, rtol=2e-3, atol=1e-8)) >= 2, "FD plateau failed")
            remainders = [abs(sample["plus"] - audit["value"] - sample["epsilon"] * derivative) for sample in samples]
            orders = [
                np.log(a / b) / np.log(ea / eb)
                for a, b, ea, eb in zip(remainders[:-1], remainders[1:], epsilons[:-1], epsilons[1:])
                if a > 1e-13 and b > 1e-13
            ]
            require(
                any(1.7 < order < 2.3 for order in orders) or max(remainders) <= 1e-9 * max(1, abs(audit["value"])),
                "Taylor remainder failed",
            )
        result["valid"] = True
    except (KeyError, IndexError, OSError, ValueError, TypeError, zipfile.BadZipFile) as error:
        result["reason"] = str(error)
    return result


def long_experiment_history(root):
    """Index retained long-window experiments before choosing another ablation."""
    rows = []
    for path in sorted((root / "optimization-m1/derivative-path").glob("long-*.json")):
        original, reference = read_evidence(root, path.relative_to(root))
        config = original.get("config", {})
        if config.get("steps", 0) < 3600:
            continue
        products = dict(original.get("terminal_products", {}))
        if "mean_heat_products" in original:
            products["mean_heat"] = original["mean_heat_products"]
        numerical = {}
        for name, product in products.items():
            if "jvp" not in product or "finite_differences" not in product:
                continue
            tangent = product["jvp"]
            samples = [
                dict(
                    epsilon=sample["epsilon"],
                    value=sample["value"],
                    passed=abs(sample["value"] - tangent) <= 1e-8 + 2e-3 * abs(tangent),
                )
                for sample in product["finite_differences"]
            ]
            numerical[name] = dict(jvp=tangent, matches=sum(row["passed"] for row in samples), samples=samples)
        rows.append(
            dict(
                evidence=reference,
                config=config,
                changes=original.get("changes", {}),
                arithmetic_variant=original.get("arithmetic_variant"),
                status=original["status"],
                seconds=original.get("seconds"),
                products=numerical,
            )
        )
    return dict(
        experiments=rows,
        rtol=2e-3,
        atol=1e-8,
        required_matches=2,
        scope="Historical experiment lookup with report hashes and recomputed endpoint checks. Empty products mean this report format supplies no endpoint summary here; execution status alone does not establish derivative acceptance. Short-window improvements do not supersede failed long-window evidence.",
    )


def recorded_worker_cost(root):
    """Count retained guard executions, including thin failure reports with logs."""
    workers, identities = {}, {}
    for path in sorted(root.glob("optimization-*/**/*.json")):
        item = json.loads(path.read_text())
        if not isinstance(item, dict):
            continue
        budget = item.get("resource_budget", {})
        if "seconds" not in budget:
            continue
        if "provenance" not in item and "demo" not in item and not path.with_suffix(".log").is_file():
            continue
        # A copied guard budget is one execution even when surrounding metadata changes.
        identity = json.dumps(budget, sort_keys=True)
        if identity in identities:
            workers[identities[identity]]["copies"].append(str(path))
        else:
            identities[identity] = str(path)
            workers[str(path)] = dict(seconds=budget["seconds"], status=item.get("status"), copies=[])
    return dict(
        recorded_worker_hours=sum(item["seconds"] for item in workers.values()) / 3600,
        workers=workers,
        scope="Sum of retained guarded worker elapsed times, including thin failure reports with matching logs. Identical guard budgets count once. Not elapsed project time, CPU/GPU hours, energy, money, or a complete execution ledger.",
    )


def derivative_frontier(measurements, *, rtol=2e-3, atol=1e-8, required_matches=2):
    """Locate sampled losses of agreement, retaining later recoveries and all scales."""
    result = {}
    for feature in ("heat", "amoc"):
        rows = []
        for row in measurements:
            ad = row[feature + "_jvp"]
            samples = [
                dict(
                    epsilon=sample["epsilon"],
                    fd=sample[feature],
                    absolute_error=abs(sample[feature] - ad),
                    passed=abs(sample[feature] - ad) <= atol + rtol * abs(ad),
                )
                for sample in row["finite_differences"]
            ]
            rows.append(dict(step=row["step"], ad=ad, matches=sum(s["passed"] for s in samples), samples=samples))
        first = next((i for i, row in enumerate(rows) if row["matches"] < required_matches), None)
        result[feature] = dict(
            first_sampled_failure=rows[first]["step"] if first is not None else None,
            preceding_sample=rows[first - 1]["step"] if first is not None and first > 0 else None,
            rows=rows,
        )
    return dict(
        rtol=rtol,
        atol=atol,
        required_matches=required_matches,
        features=result,
        scope="Sampled scalar checks; agreement can recover. This is neither a causal bracket nor a full derivative audit.",
    )


def phase_drift(measurements, *, period=360, start=1080):
    """Compare identical annual phases without treating seasonal drift as sampling noise."""
    lookup = {row["step"]: row for row in measurements if row["step"] >= start}
    pairs = [
        dict(
            step=step,
            previous_step=step - period,
            **{name: row[name + "_value"] - lookup[step - period][name + "_value"] for name in ("heat", "amoc")},
        )
        for step, row in sorted(lookup.items())
        if step - period in lookup
    ]
    return dict(
        period_steps=period,
        pairs=pairs,
        scope="Phase-matched forward drift on one trajectory; no stationarity test, sampling error, or Lyapunov claim.",
    )


def closure_relaxations(tracers, targets, volume, scales):
    """Separate positivity, shared T/S transport, and column-budget restrictions.

    Inputs contain interior cells. Face conductances absorb the positive metric
    factors, so their cone is the same as arbitrary face diffusivities.
    Each relaxation allows a separate fit for every state and wet column.
    """
    import numpy as np
    from scipy.optimize import nnls

    tracers, targets, volume, scales = map(np.asarray, (tracers, targets, volume, scales))
    if tracers.shape != targets.shape or tracers.ndim != 5 or tracers.shape[1] != 2:
        raise ValueError("Expected matching (state, tracer, x, y, level) arrays with two tracers")
    if volume.shape != tracers.shape[2:] or scales.shape != (2,) or np.any(scales <= 0):
        raise ValueError("Volume and positive tracer normalization must match the dataset")
    names = ("shared_positive", "shared_signed", "independent_positive", "independent_signed_flux")
    sums = dict.fromkeys(names, 0.0)
    for state in range(tracers.shape[0]):
        for i, j in np.ndindex(volume.shape[:2]):
            wet = volume[i, j] > 0
            nz = wet.size
            faces = np.flatnonzero(wet[:-1] & wet[1:])
            divergence = np.zeros((nz, faces.size))
            for column, k in enumerate(faces):
                divergence[k, column] = 1 / volume[i, j, k]
                divergence[k + 1, column] = -1 / volume[i, j, k + 1]
            gradients = np.diff(tracers[state, :, i, j], axis=-1)[:, faces] / scales[:, None]
            matrices = [divergence * gradient for gradient in gradients]
            shared = np.concatenate(matrices)
            independent = np.zeros((2 * nz, 2 * faces.size))
            free_flux = np.zeros_like(independent)
            for tracer in range(2):
                rows = slice(tracer * nz, (tracer + 1) * nz)
                columns = slice(tracer * faces.size, (tracer + 1) * faces.size)
                independent[rows, columns] = matrices[tracer]
                free_flux[rows, columns] = divergence
            target = (targets[state, :, i, j] / scales[:, None]).reshape(-1)
            for name, matrix, positive in zip(
                names, (shared, shared, independent, free_flux), (True, False, True, False)
            ):
                norms = np.linalg.norm(matrix, axis=0)
                matrix = matrix[:, norms > 0] / norms[norms > 0]
                if matrix.shape[1] == 0:
                    error = np.linalg.norm(target)
                elif positive:
                    _, error = nnls(matrix, target)
                else:
                    coefficients = np.linalg.lstsq(matrix, target, rcond=None)[0]
                    error = np.linalg.norm(matrix @ coefficients - target)
                sums[name] += float(error**2)
    return {name: loss / targets.size for name, loss in sums.items()}


def verify_continuation(root, parent_path, continuation_paths):
    """Accept staged completion only with matching parent hashes and passing checks."""
    parent, parent_ref = read_evidence(root, parent_path)
    stages = []
    for path in continuation_paths:
        report, reference = read_evidence(root, path)
        link = report.get("parent_report", {})
        linked = (
            Path(link.get("path", "")).resolve() == Path(parent_ref["path"]).resolve()
            and link.get("sha256") == parent_ref["sha256"]
        )
        valid = (
            linked
            and report.get("status") == "passed"
            and bool(report.get("checks"))
            and all(check["passed"] for check in report["checks"])
            and report["provenance"]["source_sha256"] == parent["provenance"]["source_sha256"]
        )
        stages.append(dict(**reference, valid=valid))
    return dict(valid=bool(stages) and all(stage["valid"] for stage in stages), stages=stages)


def _closure_program(contents):
    """Compare closure targets while allowing metrics and extra audit scales."""

    class WithoutMetrics(ast.NodeTransformer):
        def visit_Expr(self, node):
            function = node.value.func if isinstance(node.value, ast.Call) else None
            owner = function.value if isinstance(function, ast.Attribute) else None
            if isinstance(owner, ast.Attribute) and owner.attr == "metrics":
                return None
            return self.generic_visit(node)

        def visit_Assign(self, node):
            if any(
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Attribute)
                and target.value.attr == "metrics"
                for target in node.targets
            ):
                return None
            return self.generic_visit(node)

        def visit_Call(self, node):
            node.keywords = [keyword for keyword in node.keywords if keyword.arg != "coarser_scales"]
            return self.generic_visit(node)

    nodes = {
        node.name: node
        for node in ast.parse(contents["benchmarks/ad_demos/research.py"]).body
        if isinstance(node, ast.FunctionDef)
    }
    program = [
        ast.dump(WithoutMetrics().visit(nodes[name]), include_attributes=False)
        for name in ("control_indices", "mean_feature", "closure_training", "run")
    ]
    response = next(
        node
        for node in ast.parse(contents["benchmarks/ad_demos/responses.py"]).body
        if isinstance(node, ast.ClassDef) and node.name == "Response"
    )
    response.body = [node for node in response.body if not isinstance(node, ast.FunctionDef) or node.name != "audit"]
    return program + [ast.dump(response, include_attributes=False)]


def verify_equilibrium_closure(root, case_path, certificate_path):
    """Require the original closure program and source-linked fine stability evidence."""
    import numpy as np

    report, case_ref = read_evidence(root, case_path)
    evidence = [case_ref]
    if report.get("status") not in ("passed", "failed") or not report.get("completed_case"):
        return dict(valid=False, reason="case has not completed", evidence=evidence)

    def checked(reference):
        path = Path(reference["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != reference["sha256"]:
            raise ValueError(f"Evidence changed: {path}")
        return path

    def linked(reference):
        path = checked(reference)
        evidence.append(reference)
        item = json.loads(path.read_text())
        checked(item["producer"])
        return item

    try:
        certificate, certificate_ref = read_evidence(root, certificate_path)
        evidence.append(certificate_ref)
        checked(certificate["producer"])
        checked(report["producer"])
        spectrum = linked(certificate["spectrum"])
        matrix = linked(certificate["matrix"])
        native = linked(certificate["native"])
        reduction = linked(certificate["reduction"])
        if not (
            certificate["status"] == matrix["status"] == native["status"] == reduction["status"] == "passed"
            and spectrum["status"] == "measured"
            and spectrum["phase"] == "complete"
            and report["matrix_parent"] == spectrum["parent"] == native["matrix_parent"] == certificate["matrix"]
            and report["native_verification"] == certificate["native"]
            and matrix["coordinate_source"] == native["coordinate_source"] == reduction["reduction_source"]
        ):
            raise ValueError("Fine stability lineage does not match the case")
        checked(matrix["coordinate_source"])
        for name in ("local_matrix", "pressure_insertion", "pressure_rows", "layout_snapshot"):
            checked(matrix[name])
        archives = []
        for item in (report, native, reduction):
            provenance = item["provenance"]
            with zipfile.ZipFile(provenance["source_snapshot"]) as archive:
                contents = {name: archive.read(name) for name in archive.namelist()}
                observed = {name: hashlib.sha256(raw).hexdigest() for name, raw in contents.items()}
            if observed != provenance["source_sha256"]:
                raise ValueError("Source archive does not match its report")
            archives.append(contents)
        physical = {
            name for name in reduction["provenance"]["source_sha256"] if name.startswith("veros/")
        } | {
            "benchmarks/ad_demos/research_ocean.py",
            "benchmarks/ad_demos/adjusted_basin.py",
            "benchmarks/ad_demos/tracer_reference.py",
            "benchmarks/ad_demos/grid_reference.py",
        }
        if any(archives[0][name] != archives[2][name] for name in physical):
            raise ValueError("Case and reduction used different native physics or reference definitions")
        if _closure_program(archives[0]) != _closure_program(archives[2]):
            raise ValueError("Original closure program changed")
        for key in ("versions", "runtime", "native_extensions"):
            if not report["provenance"][key] == native["provenance"][key] == reduction["provenance"][key]:
                raise ValueError("Case and native verification used different runtimes")
        target = report["metrics"]["refined_reference"]
        checked(dict(path=target["dataset"], sha256=target["sha256"]))
        with np.load(checked(spectrum["snapshot"])) as arrays:
            values = arrays["values"]
        with np.load(checked(native["snapshot"])) as arrays:
            native_values, vectors, images = arrays["values"], arrays["full_vectors"], arrays["full_images"]
        residuals = np.linalg.norm(images - native_values[:, None] * vectors, axis=1) / np.linalg.norm(vectors, axis=1)
        dominant = values[np.argsort(abs(values))[::-1][:4]]
        required = (
            {
                "finite adjusted observations",
                "full-state residual",
                "stable adjusted branch",
                "resolved stability estimate",
                "adjustment sensitivity residual",
                "adjusted-state independence",
                "adjusted-gradient independence",
                "independent refined reference",
                "conservative refined tracer projection",
                "closure solver convergence",
                "reference-tendency fit reduced by 90%",
                "withheld reference tendencies improve",
                "closure-only heat/salt conservation",
                "tendency-trained closure transfers to circulation",
                "positive salinity",
                "positive finite closure",
                "initial temp inventory",
                "initial salt inventory",
            }
            | {
                "tendency_weights " + name
                for name in (
                    "full-state residual",
                    "stable adjusted branch",
                    "resolved stability estimate",
                    "adjustment sensitivity residual",
                )
            }
            | {f"prescribed {name} {harmonic} budget" for name in ("heat", "salt") for harmonic in ("mean", "seasonal")}
        )
        counts = Counter(check["name"] for check in report["checks"])
        gradients = (
            "forward/reverse primal",
            "forward/reverse directional derivative",
            "finite gradient",
            "finite-difference plateau",
            "Taylor remainder",
        )
        scientific = {
            "reference-tendency fit reduced by 90%",
            "withheld reference tendencies improve",
            "tendency-trained closure transfers to circulation",
        }
        fine_audits = report["metrics"]["refined_reference"]["adjusted_responses"]
        providers = report["provider_audits"]
        valid = (
            report["demo"] == "closure_equilibrium"
            and {key: report["config"][key] for key in ("setup", "physics", "mode", "neutral_policy")}
            == dict(setup="adjusted_basin", physics="fixed", mode="study", neutral_policy="nonstable")
            and report["metrics"]["grid_shape"] == [8, 10, 4]
            and [target["native_fine_settings"][name] for name in ("nx", "ny", "nz")] == [16, 20, 8]
            and target["projection_inventory_relative_error"] < 1e-11
            and all(counts[name] == 1 for name in required)
            and all(counts[name] == 2 for name in gradients)
            and sum(counts.values()) == len(required) + 2 * len(gradients)
            and all(check["passed"] for check in report["checks"] if check["name"] not in scientific)
            and (report["status"] == "passed") == all(check["passed"] for check in report["checks"])
            and values.shape == (20224,)
            and np.isfinite(values).all()
            and np.max(abs(values)) == certificate["spectral_radius"] < 1
            and vectors.shape == images.shape == (8, 76032)
            and np.all(residuals < np.minimum(1e-5, abs(1 - abs(native_values))))
            and all(np.min(abs(native_values - value)) < 1e-8 for value in dominant)
            and len(reduction["pressure_history_columns"]) == 320
            and max(reduction["pressure_history_columns"]) < 1e-12
            and len(reduction["inactive_checks"]) == 3
            and all(
                max(row["retained_maxima"]) < 1e-11 and row["three_step_norm_ratio"] < 1e-12
                for row in reduction["inactive_checks"]
            )
            and len(reduction["image_checks"]) == 3
            and all(row["relative_kinematic_error"] < 1e-12 for row in reduction["image_checks"])
            and len(fine_audits) == len(providers) == 1
            and fine_audits[0]["response"] == "equilibrium"
            and fine_audits[0]["heldout"]
            and fine_audits[0]["residual"] < 1e-7
            and abs(fine_audits[0]["spectral_radius"] - certificate["spectral_radius"]) < 1e-10
            and fine_audits[0]["stability_residual"] < min(1e-5, 1 - fine_audits[0]["spectral_radius"])
            and fine_audits[0]["sensitivity_residual"] < 1e-5
            and providers[0]["status"] == "verified"
            and providers[0]["full_spectrum"] == certificate["spectrum"]
            and providers[0]["full_eigenvalue_count"] == 20224
            and len(providers[0]["holdouts"]) == 2
            and all(row["relative_error"] < 1e-10 for row in providers[0]["holdouts"])
            and len(providers[0]["matched_eigenpairs"]) == 4
            and all(
                abs(row["dense_real"] + 1j * row["dense_imag"] - value) < 1e-12
                and row["value_difference"] < 1e-8
                and row["native_residual"] < min(1e-5, 1 - abs(value))
                for row, value in zip(providers[0]["matched_eigenpairs"], dominant)
            )
        )
    except (KeyError, IndexError, OSError, ValueError, TypeError, SyntaxError, zipfile.BadZipFile):
        valid = False
    return dict(valid=bool(valid), evidence=evidence)


def verify_aligned_equilibrium_closure(root, current, certificate):
    """Require same-domain equilibrium evidence and the unchanged scientific criteria."""
    import numpy as np

    result = verify_equilibrium_closure(root, current, certificate)
    if not result["valid"]:
        return result
    try:
        report, _ = read_evidence(root, current)
        if "parent_report" in report:
            def bound(record):
                path = Path(record["path"])
                if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                    raise ValueError("Continuation evidence changed")
                result["evidence"].append(record)
                return path

            parent = json.loads(bound(report["parent_report"]).read_text())
            probe = json.loads(bound(report["taylor_probe"]).read_text())
            bound(parent["producer"])
            bound(probe["producer"])
            bound(probe["target_snapshot"])
            prefix = report["retained_check_count"]
            original, resumed = parent["metrics"]["gradient_audits"], report["metrics"]["gradient_audits"]
            suffix = [
                dict(epsilon=s["epsilon"], plus=s["plus"], minus=s["minus"], central_difference=s["difference"])
                for s in probe["samples"]
            ]
            if not (
                parent["status"] == "error"
                and "Derivative validation failed: Taylor remainder" in parent["error"]
                and parent["checks"][-1]["name"] == "Taylor remainder"
                and not parent["checks"][-1]["passed"]
                and prefix == len(parent["checks"]) - 1 == 27
                and report["checks"][:prefix] == parent["checks"][:-1]
                and probe["parent"] == report["parent_report"]
                and probe["status"] == "measured"
                and probe["component_fine_residual"] < 1e-12
                and abs(probe["value"] - probe["parent_value"]) <= 1e-12
                and probe["parent_value"] == original[-1]["value"]
                and probe["derivative"] == original[-1]["derivative"]
                and [s["epsilon"] for s in probe["samples"]] == [0.1, 0.03]
                and all(
                    s["difference"] == (s["plus"] - s["minus"]) / (2 * s["epsilon"])
                    and np.isclose(s["difference"], probe["derivative"], rtol=2e-3, atol=1e-8)
                    for s in probe["samples"]
                )
                and {k: report["metrics"][k] for k in parent["metrics"] if k != "gradient_audits"}
                == {k: v for k, v in parent["metrics"].items() if k != "gradient_audits"}
                and report["metrics"]["refined_reference"] == parent["metrics"]["refined_reference"]
                and report["provider_audits"] == parent["provider_audits"]
                and report["matrix_parent"] == parent["matrix_parent"]
                and report["native_verification"] == parent["native_verification"]
                and resumed[:-1] == original[:-1]
                and {k: v for k, v in resumed[-1].items() if k != "samples"}
                == {k: v for k, v in original[-1].items() if k != "samples"}
                and resumed[-1]["samples"] == original[-1]["samples"] + suffix
            ):
                raise ValueError("Staged closure completion differs from its retained numerical evidence")
            archives = []
            for item in (parent, probe, report):
                with zipfile.ZipFile(item["provenance"]["source_snapshot"]) as archive:
                    contents = {name: archive.read(name) for name in archive.namelist()}
                if {n: hashlib.sha256(raw).hexdigest() for n, raw in contents.items()} != item["provenance"]["source_sha256"]:
                    raise ValueError("Continuation source archive changed")
                archives.append(contents)
            physical = {n for n in archives[0] if n.startswith("veros/")} | {
                "benchmarks/ad_demos/" + name + ".py"
                for name in ("research_ocean", "adjusted_basin", "tracer_reference", "grid_reference")
            }
            if any(archives[0][n] != other[n] for other in archives[1:] for n in physical):
                raise ValueError("Continuation changed the physical response")
            if _closure_program(archives[0]) != _closure_program(archives[2]):
                raise ValueError("Continuation changed the original closure program")
        geometry = verify_reference_horizontal_geometry(report)
        result["geometry"] = geometry
        result["evidence"].extend(geometry["evidence"])
        if not geometry["valid"]:
            raise ValueError("Corrected equilibrium reference physical faces are unresolved")
        metrics = report["metrics"]
        solver = metrics["closure_optimizer"]
        if not (
            solver["converged"]
            and solver["gradient_tolerance"] == 1e-7
            and solver["projected_gradient_norm"] <= 1e-7
            and len(metrics["gradient_audits"]) == 2
            and all(item["residual"] < 1e-12 for item in metrics["refined_reference"]["adjusted_responses"])
            and {item["label"] for item in metrics["adjusted_state_audits"]} >= {"baseline", "tendency_weights"}
        ):
            raise ValueError("Closure convergence or selected branch diagnostics are missing")
        for audit in metrics["adjusted_state_audits"]:
            values = [audit[key] for key in ("residual", "spectral_radius", "stability_residual", "sensitivity_residual")]
            if not (
                np.isfinite(values).all()
                and audit["residual"] < 1e-7
                and audit["spectral_radius"] < 1
                and audit["stability_residual"] < min(1e-5, 1 - audit["spectral_radius"])
                and audit["sensitivity_residual"] < 1e-5
            ):
                raise ValueError("Selected branch fails its native numerical gate")
        by_name = {item["name"]: item for item in report["checks"]}
        training = by_name["reference-tendency fit reduced by 90%"]
        if not (
            training["detail"] == metrics["tendency_training_history"]
            and training["passed"] == (training["detail"][-1] < 0.1 * metrics["gradient_audits"][0]["value"])
        ):
            raise ValueError("Training outcome differs from the original criterion")
        for name in ("withheld reference tendencies improve", "tendency-trained closure transfers to circulation"):
            check = by_name[name]
            before, after = check["detail"]
            if check["passed"] != (after < 0.5 * before):
                raise ValueError("Scientific outcome differs from the original criterion")
        if by_name["tendency-trained closure transfers to circulation"]["detail"][1] != metrics["reference_rollout_error"]:
            raise ValueError("Circulation-transfer metric changed")
        for audit in metrics["gradient_audits"]:
            samples, derivative = audit["samples"], audit["derivative"]
            epsilons = [sample["epsilon"] for sample in samples]
            if epsilons[:5] != [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]:
                raise ValueError("Original derivative scales changed")
            differences = [(s["plus"] - s["minus"]) / (2 * s["epsilon"]) for s in samples]
            remainders = [abs(s["plus"] - audit["value"] - s["epsilon"] * derivative) for s in samples]
            orders = [
                np.log(a / b) / np.log(ea / eb)
                for a, b, ea, eb in zip(remainders[:-1], remainders[1:], epsilons[:-1], epsilons[1:])
                if a > 1e-13 and b > 1e-13
            ]
            if not (
                sum(np.isclose(differences, derivative, rtol=2e-3, atol=1e-8)) >= 2
                and (any(1.7 < order < 2.3 for order in orders) or max(remainders) <= 1e-9 * max(1, abs(audit["value"])))
            ):
                raise ValueError("Original finite-difference or Taylor gate failed")
    except (KeyError, IndexError, OSError, ValueError, TypeError, SyntaxError, zipfile.BadZipFile) as error:
        result.update(valid=False, reason=str(error))
    return result


def _statistical_program(contents):
    class WithoutProgress(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            return None if node.name == "progress" else self.generic_visit(node)

        def visit_Expr(self, node):
            function = node.value.func if isinstance(node.value, ast.Call) else None
            owner = function.value if isinstance(function, ast.Attribute) else None
            if isinstance(owner, ast.Attribute) and owner.attr == "metrics":
                return None
            return self.generic_visit(node)

        def visit_Assign(self, node):
            if any(
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Attribute)
                and target.value.attr == "metrics"
                for target in node.targets
            ):
                return None
            return self.generic_visit(node)

        def visit_Call(self, node):
            node.keywords = [
                keyword for keyword in node.keywords if keyword.arg not in ("on_iteration", "on_evaluation")
            ]
            return self.generic_visit(node)

    nodes = []
    for path, names in (
        ("benchmarks/ad_demos/common.py", {"Checks", "gradient_checks"}),
        ("benchmarks/ad_demos/research.py", {"control_indices", "mean_feature", "perturbation", "run"}),
    ):
        found = {
            node.name: node
            for node in ast.parse(contents[path]).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        }
        for name in sorted(names):
            node = WithoutProgress().visit(found[name]) if name == "perturbation" else found[name]
            nodes.append(ast.dump(node, include_attributes=False))
    return nodes


def verify_statistical_continuation(root, parent_path, continuation_path):
    """Require full original checks and identical physics for a resumed study."""
    parent, parent_ref = read_evidence(root, parent_path)
    report, reference = read_evidence(root, continuation_path)
    evidence = [parent_ref, reference]
    if report.get("status") not in ("passed", "failed") or not report.get("completed_case"):
        return dict(valid=False, reason="continuation has not completed", evidence=evidence)
    link = report.get("parent_report", {})

    def config(item):
        return {key: value for key, value in item.get("config", {}).items() if key != "artifact_directory"}

    def physics(item):
        return {
            name: digest
            for name, digest in item["provenance"]["source_sha256"].items()
            if name.startswith("veros/")
            or name
            in (
                "benchmarks/ad_demos/research_ocean.py",
                "benchmarks/ad_demos/adjusted_basin.py",
                "benchmarks/ad_demos/responses.py",
            )
        }

    names = [check["name"] for check in report.get("checks", [])]
    required = {
        "warm-event probability improves",
        "ten-percent overturning target",
        "minimum-cost stationarity",
        "constraint complementarity",
        "applied heat redistribution budget",
        "applied salinity redistribution budget",
    } | {
        label + " " + check
        for label in ("heat_controls", "minimum_cost_controls")
        for check in (
            "full-state residual",
            "stable adjusted branch",
            "resolved stability estimate",
            "adjustment sensitivity residual",
        )
    }
    try:
        checkpoint_valid = True
        if "checkpoint_report" in report:
            linked = {}
            for name in ("checkpoint_report", "handoff_report", "derivative_pilot", "derivative_verification"):
                item, item_ref = read_evidence(root, report[name]["path"])
                if item_ref["sha256"] != report[name]["sha256"]:
                    return dict(valid=False, reason="checkpoint evidence changed", evidence=evidence)
                linked[name] = item
                evidence.append(item_ref)
            checkpoint, handoff, pilot, verification = (
                linked[name]
                for name in ("checkpoint_report", "handoff_report", "derivative_pilot", "derivative_verification")
            )
            saved = checkpoint["metrics"]["perturbation_checkpoints"]["event"]
            prefix = saved["history"] if saved["stage"] == "accepted" else saved["history"][:-1]
            parent_gradient = [
                check["detail"] for check in parent["checks"] if check["name"] == "finite statistical gradient"
            ][-1]
            reused = list(range(17)) + list(range(26, 32))
            checkpoint_valid = (
                checkpoint["status"] in ("resource_stop", "error")
                and checkpoint["parent_report"] == report["parent_report"]
                and config(checkpoint) == config(parent)
                and physics(checkpoint) == physics(parent)
                and all(
                    checkpoint["provenance"][key] == parent["provenance"][key]
                    for key in ("versions", "runtime", "native_extensions")
                )
                and handoff["status"] == "intentional_checkpoint_handoff"
                and handoff["checkpoint_report"] == report["checkpoint_report"]
                and handoff["event_checkpoint"] == saved
                and pilot["status"] == verification["status"] == "passed"
                and verification["pytest_exit_code"] == 0
                and pilot["parent_report"] == report["parent_report"]
                and config(pilot) == config(parent)
                and physics(pilot) == physics(parent)
                and all(
                    pilot["provenance"][key] == parent["provenance"][key]
                    for key in ("versions", "runtime", "native_extensions")
                )
                and pilot["expected_vjp_gradient"] == parent_gradient
                and len(pilot["gradient"]) == len(parent_gradient)
                and all(
                    abs(actual - expected) <= 1e-12 + 1e-7 * abs(expected)
                    for actual, expected in zip(pilot["gradient"], parent_gradient)
                )
                and all(
                    verification["provenance"]["source_sha256"][name] == report["provenance"]["source_sha256"][name]
                    for name in (
                        "benchmarks/ad_demos/common.py",
                        "benchmarks/ad_demos/finite_response.py",
                        "benchmarks/ad_demos/inverse.py",
                    )
                )
                and saved["stage"] in ("accepted", "gradient", "complete")
                and 0 <= saved["iteration"] <= 8
                and len(prefix) == saved["iteration"]
                and report["event_checkpoint_reuse"]
                == dict(checkpoint=saved, remaining_iterations=8 - saved["iteration"])
                and report["metrics"]["climate_event_history"][: len(prefix)] == prefix
                and report["reused_check_indices"] == reused
                and all(report["checks"][index] == parent["checks"][index] for index in reused)
            )
        source_contents = []
        for item in (parent, report):
            expected = item["provenance"]["source_sha256"]
            with zipfile.ZipFile(item["provenance"]["source_snapshot"]) as archive:
                contents = {name: archive.read(name) for name in archive.namelist()}
            if {name: hashlib.sha256(raw).hexdigest() for name, raw in contents.items()} != expected:
                return dict(valid=False, reason="source archive does not match its report", evidence=evidence)
            source_contents.append(contents)
        valid = (
            parent.get("demo") == report.get("demo") == "perturbation_statistics"
            and Path(link.get("path", "")).resolve() == Path(parent_ref["path"]).resolve()
            and link.get("sha256") == parent_ref["sha256"]
            and config(parent) == config(report)
            and config(parent).get("setup") == "adjusted_basin"
            and config(parent).get("mode") == "study"
            and bool(physics(parent))
            and checkpoint_valid
            and physics(parent) == physics(report)
            and _statistical_program(source_contents[0]) == _statistical_program(source_contents[1])
            and all(
                parent["provenance"][key] == report["provenance"][key]
                for key in ("versions", "runtime", "native_extensions")
            )
            and all(
                parent["metrics"][key] == report["metrics"][key]
                for key in (
                    "model_settings",
                    "steps",
                    "period_days",
                    "statistical_windows",
                    "burnin_years",
                    "climate_event_thresholds",
                    "controls",
                )
            )
            and len(names) >= 67
            and required <= set(names)
            and names[: len(parent.get("checks", []))] == [check["name"] for check in parent.get("checks", [])]
            and (report["status"] == "passed") == all(check["passed"] for check in report["checks"])
        )
    except (KeyError, IndexError, OSError, ValueError, SyntaxError, zipfile.BadZipFile):
        valid = False
    return dict(valid=bool(valid), evidence=evidence)


def verify_statistical_exclusion(root, case_reference):
    """Keep a stopped case distinct from its source-matched information bound."""
    names = (
        "statistics-observation-exclusion-verified.json",
        "statistics-information-bound-verification.json",
        "statistics-information-bound.json",
    )
    paths = [f"optimization-continuation/{name}" for name in names]
    if not all((root / path).exists() for path in paths):
        return dict(valid=False, evidence=[])
    (excluded, exclusion_ref), (proof, proof_ref), (bound, bound_ref) = [read_evidence(root, path) for path in paths]
    case = json.loads(Path(case_reference["path"]).read_text())
    sources = proof.get("required_model_source_sha256", {})
    valid = (
        excluded.get("status") == "investigated_scientific_exclusion"
        and excluded.get("case") == "observation_statistics"
        and excluded.get("parent_report", {}).get("sha256") == case_reference["sha256"]
        and excluded.get("bound_report", {}).get("sha256") == bound_ref["sha256"]
        and excluded.get("verification_report", {}).get("sha256") == proof_ref["sha256"]
        and proof.get("status") == "passed"
        and proof.get("original_target_excluded") is True
        and bound.get("status") == "measured"
        and bool(bound.get("checks"))
        and all(check["passed"] for check in bound["checks"])
        and bound.get("metrics", {}).get("target_excluded") is True
        and 0 <= proof.get("maximum_variance_reduction", 1) < 0.2
        and bool(sources)
        and all(case.get("provenance", {}).get("source_sha256", {}).get(k) == v for k, v in sources.items())
        and all(bound.get("provenance", {}).get("source_sha256", {}).get(k) == v for k, v in sources.items())
        and {case_reference["sha256"], bound_ref["sha256"]}
        <= {parent["sha256"] for parent in proof.get("parent_reports", [])}
        and any(
            check["name"] == "future-transport variance reduced by 20%" and not check["passed"]
            for check in case.get("checks", [])
        )
    )
    return dict(valid=valid, evidence=[exclusion_ref, proof_ref, bound_ref])


def inventory(root):
    source = Path(__file__).resolve().parents[2] / "veros/integration.py"
    prepared = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "PreparedIntegrator"
    )
    methods = {node.name for node in prepared.body if isinstance(node, ast.FunctionDef)}
    rows = []
    for name, case in CASES.items():
        if case.task == "geometry" or case.response == "statistics":
            relative = f"optimization-continuation/statistics-{case.task}/result.json"
            if case.task != "geometry" and (root / relative).exists():
                report, reference = read_evidence(root, relative)
                continuation = dict(valid=False, evidence=[])
                if name == "perturbation_statistics":
                    for resumed in (
                        "optimization-continuation/statistics-perturbation-resume/result.json",
                        "optimization-continuation/statistics-perturbation-forward-resume/result.json",
                    ):
                        if (root / resumed).exists():
                            candidate = verify_statistical_continuation(root, relative, resumed)
                            if candidate["valid"] or not continuation["valid"]:
                                continuation = candidate
                            if candidate["valid"]:
                                report, reference = read_evidence(root, resumed)
                failed = [check["name"] for check in report.get("checks", []) if not check["passed"]]
                complete = (
                    report.get("demo") == name
                    and report.get("config", {}).get("setup") == "adjusted_basin"
                    and report.get("config", {}).get("mode") == "study"
                    and bool(report.get("checks"))
                    and report.get("status") in ("passed", "failed")
                )
                exclusion = (
                    verify_statistical_exclusion(root, reference)
                    if name == "observation_statistics"
                    and report.get("config", {}).get("setup") == "adjusted_basin"
                    and report.get("config", {}).get("mode") == "study"
                    else dict(valid=False, evidence=[])
                )
                rows.append(
                    dict(
                        case=name,
                        outcome=(
                            "scientific_exclusion"
                            if exclusion["valid"]
                            else (
                                "all_checks_passed"
                                if complete and not failed
                                else "checks_failed" if complete else "incomplete"
                            )
                        ),
                        recorded_status=report["status"],
                        failed_checks=failed,
                        original_checks_complete=complete,
                        evidence=[
                            reference,
                            *[item for item in continuation["evidence"] if item["path"] != reference["path"]],
                            *exclusion["evidence"],
                        ],
                        continuation_validation=continuation,
                        scope="Forced dissipative basin study; stable periodic invariant statistics.",
                    )
                )
                continue
            missing = sorted(set(case.requirements) - methods)
            unsupported_response = False
            if case.task == "geometry":
                from .geometry_reference import require_response

                try:
                    require_response(case.response)
                except NotImplementedError:
                    unsupported_response = True
            attempts = []
            geometry_validation = dict(valid=False, evidence=[])
            if case.task == "geometry":
                for suffix in (
                    "current", "deferred", "warm-current", "phase-release-current", "validation-resume", "design-resume"
                ):
                    relative = f"optimization-continuation/geometry-{case.response}-{suffix}/result.json"
                    if (root / relative).exists():
                        attempt, evidence = read_evidence(root, relative)
                        item = dict(evidence=evidence, producer_status=attempt.get("status"))
                        guard_path = f"optimization-continuation/geometry-{case.response}-{suffix}-guard.json"
                        if (root / guard_path).exists():
                            guard, guard_reference = read_evidence(root, guard_path)
                            item.update(
                                guard_evidence=guard_reference,
                                guard_status=guard.get("status"),
                                stop_reason=guard.get("stop_reason"),
                            )
                        attempts.append(item)
                completion = "optimization-continuation/geometry-local-design-resume/result.json"
                if name == "geometry_local" and (root / completion).exists():
                    from .geometry_evidence import verify_local_geometry

                    geometry_validation = verify_local_geometry(root, completion)
                    if geometry_validation["valid"]:
                        report, reference = read_evidence(root, completion)
                        failed = [item["name"] for item in report["checks"] if not item["passed"]]
                        rows.append(
                            dict(
                                case=name,
                                outcome="checks_failed" if failed else "all_checks_passed",
                                recorded_status=report["status"],
                                failed_checks=failed,
                                original_checks_complete=True,
                                reference_response_implemented=True,
                                continuation_validation=geometry_validation,
                                attempts=attempts,
                                evidence=[reference, *geometry_validation["evidence"]],
                                scope=geometry_validation["scope"],
                            )
                        )
                        continue
            rows.append(
                dict(
                    case=name,
                    outcome=(
                        "missing_interface"
                        if missing
                        else "missing_reference_response" if unsupported_response else "unverified_configuration"
                    ),
                    missing_methods=missing,
                    reference_response_implemented=not unsupported_response,
                    continuation_validation=geometry_validation,
                    attempts=attempts,
                    evidence=[item["evidence"] for item in attempts],
                )
            )
            continue
        if case.task == "closure":
            relative = f"optimization-m2/analytic-reference-verification/{name}.json"
            equilibrium = "optimization-continuation/closure-equilibrium-aligned-density/result.json"
            resumed = "optimization-continuation/closure-equilibrium-aligned-resume/result.json"
            if (root / resumed).exists():
                equilibrium = resumed
            certificate = "optimization-continuation/aligned-fine-density-spectrum-certificate.json"
            if case.response == "equilibrium" and (root / equilibrium).exists() and (root / certificate).exists():
                validation = verify_aligned_equilibrium_closure(root, equilibrium, certificate)
                if validation["valid"]:
                    report, reference = read_evidence(root, equilibrium)
                    failed = [check["name"] for check in report["checks"] if not check["passed"]]
                    rows.append(
                        dict(
                            case=name,
                            outcome="checks_failed" if failed else "all_checks_passed",
                            recorded_status=report["status"],
                            failed_checks=failed,
                            original_checks_complete=True,
                            evidence=validation["evidence"],
                            aligned_case_validation=validation,
                            scope="Forced dissipative basin with a corrected independent equilibrium reference.",
                        )
                    )
                    continue
            seasonal = "optimization-continuation/closure-seasonal-aligned-current/result.json"
            if case.response == "seasonal" and (root / seasonal).exists():
                validation = verify_aligned_seasonal_closure(root, seasonal)
                if validation["valid"]:
                    report, reference = read_evidence(root, seasonal)
                    failed = [check["name"] for check in report["checks"] if not check["passed"]]
                    rows.append(
                        dict(
                            case=name,
                            outcome="checks_failed" if failed else "all_checks_passed",
                            recorded_status=report["status"],
                            failed_checks=failed,
                            original_checks_complete=True,
                            evidence=validation["evidence"],
                            aligned_case_validation=validation,
                            scope="Forced dissipative basin with a corrected independent seasonal reference.",
                        )
                    )
                    continue
            aligned = f"optimization-continuation/closure-{case.response}-aligned/result.json"
            refined = f"optimization-continuation/closure-{case.response}-aligned-refined/result.json"
            if (root / refined).exists():
                aligned = refined
            if case.response in ("local", "trajectory") and (root / aligned).exists():
                validation = verify_aligned_finite_closure(root, aligned, relative)
                report, reference = read_evidence(root, aligned)
                failed = [check["name"] for check in report.get("checks", []) if not check["passed"]]
                rows.append(
                    dict(
                        case=name,
                        outcome=(
                            ("checks_failed" if failed else "all_checks_passed")
                            if validation["valid"]
                            else (
                                "incomplete" if validation.get("geometry", {}).get("valid") else "unresolved_reference"
                            )
                        ),
                        recorded_status=report["status"],
                        failed_checks=failed,
                        original_checks_complete=validation["valid"],
                        evidence=validation["evidence"],
                        aligned_case_validation=validation,
                    )
                )
                continue
            if case.response == "equilibrium":
                current = "optimization-continuation/closure-equilibrium-current/result.json"
                certificate = "optimization-continuation/fine-spectrum-certificate.json"
                if (root / current).exists() and (root / certificate).exists():
                    verification = verify_equilibrium_closure(root, current, certificate)
                    if verification["valid"]:
                        report, reference = read_evidence(root, current)
                        failed = [check["name"] for check in report["checks"] if not check["passed"]]
                        rows.append(
                            dict(
                                case=name,
                                outcome="checks_failed" if failed else "all_checks_passed",
                                recorded_status=report["status"],
                                failed_checks=failed,
                                original_checks_complete=True,
                                evidence=verification["evidence"],
                                reference_validation=verification,
                                scope="Forced dissipative basin study with independent refined equilibrium reference.",
                            )
                        )
                        continue
                _, reference = read_evidence(root, "optimization-m2/fine-production-linear-verification/products.json")
                _, stability = read_evidence(root, "optimization-m2/fine-ritz-spectrum-investigation/products.json")
                rows.append(dict(case=name, outcome="unresolved_reference", evidence=[reference, stability]))
                continue
        elif case.response in ("equilibrium", "seasonal"):
            relative = f"optimization-m2/current-verification/{name}.json"
        else:
            directory = "current-verification" if case.response == "local" else "corrected-gpu-verification"
            if name == "sensitivity_trajectory":
                directory = "current-gpu-verification"
            relative = f"optimization-m1/{directory}/{name}.json"
        if not (root / relative).exists():
            rows.append(dict(case=name, outcome="missing_evidence", evidence=[]))
            continue
        report, reference = read_evidence(root, relative)
        failed = [check["name"] for check in report.get("checks", []) if not check["passed"]]
        complete = bool(report.get("checks")) and report.get("status") in ("passed", "failed")
        evidence = [reference]
        if name == "closure_seasonal":
            continuation = verify_continuation(
                root,
                relative,
                [
                    "optimization-m2/seasonal-closure-resume/reference.json",
                    "optimization-m2/seasonal-closure-resume/audit.json",
                ],
            )
            complete = continuation["valid"]
            evidence += continuation["stages"]
        outcome = "all_checks_passed" if complete and not failed else "checks_failed" if complete else "incomplete"
        rows.append(
            dict(case=name, outcome=outcome, recorded_status=report["status"], failed_checks=failed, evidence=evidence)
        )
    for row in rows:
        if CASES[row["case"]].task != "closure" or not row["evidence"]:
            continue
        path = Path(row["evidence"][0]["path"])
        selected = json.loads(path.read_text())
        if "refined_reference" not in selected.get("metrics", {}):
            continue
        geometry = verify_reference_horizontal_geometry(selected)
        row["reference_geometry_validation"] = geometry
        if not geometry["valid"]:
            row["recorded_outcome"] = row["outcome"]
            row["outcome"] = "unresolved_reference"
            row["original_program_checks_recorded"] = True
            row["original_checks_complete"] = False
        for item in geometry["evidence"]:
            if item not in row["evidence"]:
                row["evidence"].append(item)
    return dict(
        counts=dict(Counter(row["outcome"] for row in rows)),
        cases=rows,
        scope="Explicitly selected preserved configurations; adjusted basin study passes are not global acceptance passes.",
    )


def audit(root):
    started = time.perf_counter()
    producer = Path(__file__)
    report = dict(
        producer=dict(path=str(producer), sha256=hashlib.sha256(producer.read_bytes()).hexdigest()),
        inventory=inventory(root),
    )
    parent, reference = read_evidence(root, "optimization-m1/derivative-path/long-native-gpu.json")
    report["long_response"] = dict(
        evidence=reference,
        derivative_frontier=derivative_frontier(parent["measurements"]),
        phase_drift=phase_drift(parent["measurements"]),
        experiment_history=long_experiment_history(root),
    )
    if (root / "optimization-triage/incoming-secant.json").exists():
        segment, reference = read_evidence(root, "optimization-triage/incoming-secant.json")
        report["long_response"]["incoming_secant_experiment"] = dict(
            evidence=reference, status=segment["status"], measurements=segment.get("measurements", [])
        )
    transport_path = "optimization-continuation/wgrid-transport-current-completion.json"
    if (root / transport_path).exists():
        transport, reference = read_evidence(root, transport_path)
        pilot, pilot_ref = read_evidence(root, transport["global_diagnostic"]["path"])
        if pilot_ref["sha256"] != transport["global_diagnostic"]["sha256"]:
            raise ValueError("Global W-grid diagnostic changed after its verification")
        report["long_response"]["wgrid_transport_diagnostic"] = dict(
            verification=reference,
            evidence=pilot_ref,
            status=pilot["status"],
            stopped_day=pilot["stopped_day"],
            trigger=pilot.get("diagnostic_trigger"),
            scope=pilot["scope"],
        )
    midpoint_path = "optimization-continuation/wgrid-midpoint-verification.json"
    if (root / midpoint_path).exists():
        midpoint, reference = read_evidence(root, midpoint_path)
        report["long_response"]["early_midpoint_diagnostics"] = dict(
            evidence=reference,
            status=midpoint["status"],
            finding=midpoint["finding"],
            branches=midpoint["early_surface_branches"],
            ten_year_derivative_verified=midpoint["ten_year_derivative_verified"],
            matrix_cases_cleared=midpoint["matrix_cases_cleared"],
        )
    import numpy as np

    local = next(row for row in report["inventory"]["cases"] if row["case"] == "closure_local")
    closure, reference = read_evidence(root, Path(local["evidence"][0]["path"]).resolve())
    dataset = closure["metrics"]["refined_reference"]
    path = Path(dataset["dataset"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != dataset["sha256"]:
        raise ValueError("Closure dataset hash does not match its parent report")
    with np.load(path) as data:
        target = data["train_vertical_correction"]
        interior = target[:, :, 2:-2, 2:-2]
        losses = closure_relaxations(
            data["train_tracers"],
            interior,
            data["coarse_volume"],
            data["training_normalization"],
        )
        # Match the parent objective's averaging over its zero halo entries.
        losses = {name: loss * interior.size / target.size for name, loss in losses.items()}
    if not np.isclose(losses["shared_positive"], dataset["positive_flux_loss_lower_bound"], rtol=1e-10, atol=1e-12):
        raise ValueError("Independent conductance fit does not reproduce the preserved diffusivity bound")
    report["closure_relaxations"] = dict(
        evidence=reference,
        dataset=dict(path=str(path), sha256=digest),
        losses=losses,
        preserved_certified_bound=dataset["positive_flux_loss_lower_bound"],
        scope="Independent column fits on the saved local training data. Signed transport and independent fluxes are diagnostic relaxations, not adopted physical closures or rollout predictions.",
    )
    energy_path = "optimization-continuation/wgrid-energy-completion.json"
    if (root / energy_path).exists():
        energy, reference = read_evidence(root, energy_path)
        report["geometry_energy_operators"] = dict(
            evidence=reference,
            status=energy["status"],
            verified=energy["verified"],
            complete_partial_cell_turbulence_support=energy["complete_partial_cell_turbulence_support"],
            public_turbulence_guards_removed=energy["public_turbulence_guards_removed"],
            remaining=energy["remaining"],
        )
    advection_path = "optimization-continuation/wgrid-advection-completion.json"
    if (root / advection_path).exists():
        advection, reference = read_evidence(root, advection_path)
        report["geometry_energy_advection"] = dict(
            evidence=reference,
            status=advection["status"],
            verified=advection["verified"],
            complete_partial_cell_turbulence_support=advection["complete_partial_cell_turbulence_support"],
            public_turbulence_guards_removed=advection["public_turbulence_guards_removed"],
            remaining=advection["remaining"],
        )
    remapping_path = "optimization-continuation/wgrid-energy-remap-completion.json"
    if (root / remapping_path).exists():
        remapping, reference = read_evidence(root, remapping_path)
        report["geometry_energy_remapping"] = dict(
            evidence=reference,
            status=remapping["status"],
            verified=remapping["verified"],
            full_cell_energy_vertical_grid_support=remapping["full_cell_energy_vertical_grid_support"],
            complete_partial_cell_turbulence_support=remapping["complete_partial_cell_turbulence_support"],
            public_turbulence_guards_removed=remapping["public_turbulence_guards_removed"],
            remaining=remapping["remaining"],
        )
    turbulence_path = "optimization-continuation/wgrid-turbulence-settings-completion.json"
    if (root / turbulence_path).exists():
        turbulence, reference = read_evidence(root, turbulence_path)
        report["geometry_turbulence_settings"] = dict(
            evidence=reference,
            status=turbulence["status"],
            verified=turbulence["verified"],
            scope=turbulence["scope"],
            complete_partial_cell_turbulence_support=turbulence["complete_partial_cell_turbulence_support"],
            public_turbulence_guards_removed=turbulence["public_turbulence_guards_removed"],
            remaining=turbulence["remaining"],
        )
    support_path = "optimization-continuation/wgrid-tke-eke-support-verification.json"
    if (root / support_path).exists():
        support, reference = read_evidence(root, support_path)
        report["geometry_tke_eke_support"] = dict(
            evidence=reference,
            status=support["status"],
            verified=support["verified"],
            partial_cell_tke_eke_support=support["partial_cell_tke_eke_support"],
            removed_guards=support["removed_guards"],
            remaining_unsupported_physics=support["remaining_unsupported_physics"],
            global_scope=support["global_scope"],
            remaining=support["remaining"],
        )
    signs_path = "optimization-continuation/global-partial-energy-sign-verification.json"
    if (root / signs_path).exists():
        signs, reference = read_evidence(root, signs_path)
        report["global_energy_signs"] = dict(
            evidence=reference,
            status=signs["status"],
            global_default_energy_positivity_passed=signs["global_default_energy_positivity_passed"],
            full_cell_limit_also_has_negative_energies=signs["full_cell_limit_also_has_negative_energies"],
            finding=signs["finding"],
        )
    for key, name in (
        ("reference_domain_alignment", "reference-domain-alignment-audit"),
        ("aligned_finite_closures", "aligned-finite-closure-refined-audit"),
        ("geometry_remap_derivatives", "remap-coincident-completion"),
        ("geometry_reference_progress", "geometry-reference-progress"),
        ("production_equilibrium_root", "aligned-fine-equilibrium-density-root"),
        ("density_anomaly_global_pilot", "density-anomaly-global-pilot/products"),
        ("geometry_realized_transport", "geometry-realized-transport-current"),
        ("equilibrium_closure_attempt", "closure-equilibrium-aligned-density/result"),
        ("equilibrium_closure_completion", "closure-equilibrium-aligned-resume/result"),
        ("geometry_trajectory_primal", "global-geometry-trajectory-public-primal"),
        ("geometry_callback_context", "routine-context-current"),
        ("geometry_adjusted_equilibrium_fixture", "adjusted-geometry-equilibrium-callback-current"),
        ("geometry_adjusted_periodic_fixtures", "adjusted-geometry-periodic-preflight"),
        ("geometry_adjusted_dispatch", "adjusted-geometry-dispatch-current"),
        ("geometry_grid_trial_admissibility", "geometry-grid-trial-admissibility"),
        ("geometry_admissible_stages", "geometry-admissible-stages-current"),
        ("geometry_local_completion", "geometry-local-completion-verified"),
        ("geometry_cuda_preflight", "gpu-native-geometry-host-preflight"),
        ("callback_device_cpu_verification", "callback-device-cpu-current"),
        ("geometry_cuda_primal", "gpu-geometry-primal-profile"),
        ("geometry_cuda_transpose", "gpu-geometry-transpose-current"),
        ("statistical_stability_provider", "statistical-stability-provider-current"),
        ("statistical_reference_provider", "statistical-reference-provider-native-current"),
        ("geometry_trajectory_initial_derivative", "geometry-trajectory-initial-derivative-preflight/result"),
        ("geometry_trajectory_cold_inverse", "geometry-trajectory-inverse-resume/result"),
        ("geometry_trajectory_linear_model", "geometry-trajectory-matrix-diagnostic/result"),
        ("inverse_admissible_controls", "inverse-admissible-controls-focused"),
        ("inverse_gradient_initialization", "inverse-gradient-start-verified"),
        (
            "aligned_equilibrium_progress",
            "aligned-equilibrium-progress-current"
            if (root / "optimization-continuation/aligned-equilibrium-progress-current.json").exists()
            else "aligned-equilibrium-progress",
        ),
    ):
        relative = f"optimization-continuation/{name}.json"
        if (root / relative).exists():
            measurement, reference = read_evidence(root, relative)
            report[key] = dict(
                evidence=reference,
                **{name: value for name, value in measurement.items() if name != "producer"},
            )
    seasonal_path = "optimization-continuation/aligned-fine-seasonal-root.json"
    if (root / seasonal_path).exists():
        seasonal, reference = read_evidence(root, seasonal_path)
        report["aligned_seasonal_state"] = dict(
            evidence=reference,
            status=seasonal["status"],
            root_converged=seasonal["root_converged"],
            residual=seasonal["residual"],
            independent_state_residual=seasonal["independent_state_residual"],
            stability_verified=False,
            implicit_sensitivity_verified=False,
            closure_case_completed=False,
        )
        stability_path = "optimization-continuation/aligned-fine-seasonal-recycled-stability.json"
        refined_stability = "optimization-continuation/aligned-fine-seasonal-recycled-refined-stability.json"
        if (root / refined_stability).exists():
            stability_path = refined_stability
        if (root / stability_path).exists():
            stability, stability_reference = read_evidence(root, stability_path)
            verified = stability.get("status") == "passed" and stability.get("stability_verified") is True
            report["aligned_seasonal_state"].update(
                stability_evidence=stability_reference,
                stability_status=stability.get("status"),
                stability_verified=verified,
                spectral_radius=stability.get("spectral_radius"),
                stability_residual=stability.get("stability_residual"),
            )
    report["cost"] = recorded_worker_cost(root)
    report["seconds"] = time.perf_counter() - started
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                counts=report["inventory"]["counts"],
                cost_hours=report["cost"]["recorded_worker_hours"],
                seconds=report["seconds"],
            )
        )
    )


if __name__ == "__main__":
    main()
