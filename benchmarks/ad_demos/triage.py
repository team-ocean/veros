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
    contents = path.read_bytes()
    report = json.loads(contents)
    return report, dict(path=str(path), sha256=hashlib.sha256(contents).hexdigest())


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
        physical = {name for name in reduction["provenance"]["source_sha256"] if name.startswith("veros/")} | {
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
                if {n: hashlib.sha256(raw).hexdigest() for n, raw in contents.items()} != item["provenance"][
                    "source_sha256"
                ]:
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
            values = [
                audit[key] for key in ("residual", "spectral_radius", "stability_residual", "sensitivity_residual")
            ]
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
        if (
            by_name["tendency-trained closure transfers to circulation"]["detail"][1]
            != metrics["reference_rollout_error"]
        ):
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
                and (
                    any(1.7 < order < 2.3 for order in orders) or max(remainders) <= 1e-9 * max(1, abs(audit["value"]))
                )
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
            observation_completion = "optimization-continuation/statistics-observation-ensemble-completion/result.json"
            if name == "observation_statistics" and (root / observation_completion).exists():
                from .observation_evidence import verify_observation_completion

                validation = verify_observation_completion(root, observation_completion)
                if validation["valid"]:
                    report, reference = read_evidence(root, observation_completion)
                    failed = [item["name"] for item in report["checks"] if not item["passed"]]
                    exclusion = verify_statistical_exclusion(root, report["parents"][0])
                    rows.append(
                        dict(
                            case=name,
                            outcome="checks_failed" if failed else "all_checks_passed",
                            recorded_status=report["status"],
                            failed_checks=failed,
                            original_checks_complete=True,
                            ensemble_validation=validation,
                            target_exclusion=exclusion,
                            evidence=[reference, *validation["evidence"], *exclusion["evidence"]],
                            scope="Original archived-source basin study; complete ensemble with scientific failures retained.",
                        )
                    )
                    continue
            corrected_statistics = "optimization-continuation/closure-statistics-aligned-case-current/result.json"
            if name == "closure_statistics" and (root / corrected_statistics).exists():
                from .statistical_case_evidence import verify_aligned_closure

                validation = verify_aligned_closure(root, corrected_statistics)
                if validation["valid"]:
                    report, reference = read_evidence(root, corrected_statistics)
                    failed = [item["name"] for item in report["checks"] if not item["passed"]]
                    rows.append(
                        dict(
                            case=name,
                            outcome="checks_failed" if failed else "all_checks_passed",
                            recorded_status=report["status"],
                            failed_checks=failed,
                            original_checks_complete=True,
                            aligned_case_validation=validation,
                            evidence=[reference, *validation["evidence"]],
                            scope="Forced dissipative basin study with a corrected independent statistical reference.",
                        )
                    )
                    continue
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
                    "current",
                    "gpu-current",
                    "deferred",
                    "warm-current",
                    "phase-release-current",
                    "initial-derivative-preflight",
                    "inverse-resume",
                    "matrix-diagnostic",
                    "gradient-start-resume",
                    "validation-resume",
                    "current-grid-audit",
                    "current-grid-audit-expanded-memory",
                    "design-resume",
                ):
                    relative = f"optimization-continuation/geometry-{case.response}-{suffix}/result.json"
                    if (root / relative).exists():
                        attempt, evidence = read_evidence(root, relative)
                        item = dict(evidence=evidence, producer_status=attempt.get("status"))
                        guard_path = f"optimization-continuation/geometry-{case.response}-{suffix}-guard.json"
                        if suffix == "gpu-current":
                            guard_path = f"optimization-continuation/global-geometry-{case.response}-{suffix}-guard.json"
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
        ("geometry_annual_initial_fixture", "adjusted-geometry-annual-preflight"),
        ("geometry_annual_direct_map_fixture", "adjusted-geometry-annual-direct-map-preflight"),
        ("geometry_annual_native_products", "annual-geometry-native-product-diagnostic"),
        ("geometry_annual_cfl_fixture", "adjusted-geometry-annual-cfl-preflight"),
        ("geometry_annual_progress_fixture", "adjusted-geometry-annual-progress-preflight"),
        ("stability_direct_map_verification", "stability-direct-map-verification"),
        ("stability_direct_map_native", "stability-direct-map-native-current"),
        ("stability_direct_map_regressions", "stability-direct-map-regressions-current"),
        ("global_geometry_storage_preflight", "global-adjustment-storage-preflight"),
        ("global_geometry_active_coordinates", "global-active-coordinate-count"),
        ("global_seasonal_saved_product_gpu", "global-seasonal-saved-product-gpu-current/result"),
        ("global_seasonal_residual_fields", "global-seasonal-residual-fields"),
        ("global_seasonal_forward_preparation_gpu", "global-seasonal-forward-preparation-gpu/result"),
        ("native_dry_coordinate_certificate", "native-dry-coordinate-certificate-verified"),
        ("native_wet_krylov_verification", "native-wet-krylov-verification"),
        ("native_wet_krylov_current", "native-wet-krylov-current"),
        ("global_wet_krylov_storage", "global-wet-krylov-storage-preflight/result"),
        ("global_wet_krylov_geometry_storage", "global-wet-krylov-geometry-storage/result"),
        ("global_wet_storage_verification", "global-wet-storage-verification-current"),
        ("wet_krylov_regressions", "wet-krylov-regressions-current"),
        ("wet_krylov_public_native", "wet-krylov-public-native-current"),
        ("global_equilibrium_gpu_current", "geometry-equilibrium-gpu-current/result"),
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
        ("geometry_trajectory_inverse", "geometry-trajectory-gradient-start-resume/result"),
        ("geometry_trajectory_grid_derivative", "geometry-trajectory-validation-resume/result"),
        ("geometry_trajectory_current_grid_audit", "geometry-trajectory-current-grid-audit/result"),
        (
            "geometry_trajectory_current_grid_audit_expanded_memory",
            "geometry-trajectory-current-grid-audit-expanded-memory/result",
        ),
        ("geometry_trajectory_grid_gate_audit", "geometry-trajectory-grid-gate-audit"),
        ("geometry_trajectory_grid_finer_probe", "geometry-trajectory-grid-finer-probe/result"),
        ("geometry_trajectory_grid_final_scales", "geometry-trajectory-grid-final-scales/result"),
        ("geometry_trajectory_initial_map_fields", "geometry-trajectory-initial-map-fields/result"),
        ("geometry_trajectory_initial_map_all_fields", "geometry-trajectory-initial-map-all-fields/result"),
        ("geometry_trajectory_rollout_frontier", "geometry-trajectory-rollout-frontier/result"),
        ("geometry_rollout_frontier_verification", "geometry-rollout-frontier-verification"),
        ("trajectory_evidence_regressions", "trajectory-evidence-regressions-current"),
        ("statistical_aligned_reference", "closure-statistics-aligned-reference-baseline-current/result"),
        ("statistical_reference_verification", "statistical-aligned-reference-verification"),
        ("statistical_aligned_closure", "closure-statistics-aligned-case-current/result"),
        ("statistical_closure_verification", "statistical-aligned-closure-verification"),
        ("gpu_adjusted_diagnostics_primed", "gpu-adjusted-diagnostics-primed"),
        ("gpu_adjusted_diagnostics", "gpu-adjusted-diagnostics-public-current"),
        ("cpu_adjusted_diagnostics_completion", "ocean-diagnostic-device-cpu-completion"),
        ("cpu_adjusted_diagnostics_dispatch", "ocean-diagnostic-cpu-dispatch-current"),
        ("tke_surface_damping_audit", "tke-surface-damping-audit"),
        ("tke_surface_constraint_pilot", "tke-surface-constraint-pilot/result"),
        ("tke_surface_constraint_frontier", "tke-surface-constraint-frontier/products"),
        ("tke_surface_constraint_annual", "tke-surface-constraint-annual/result"),
        ("tke_surface_constraint_column_audit", "tke-surface-constraint-column-audit"),
        ("tke_surface_constraint_field_audit", "tke-surface-constraint-field-audit"),
        ("tke_surface_constraint_long", "tke-surface-constraint-long/result"),
        ("tke_surface_constraint_finer", "tke-surface-constraint-finer/result"),
        ("tke_surface_constraint_failure_fields", "tke-surface-constraint-failure-field-audit"),
        ("tke_surface_constraint_failure_localization", "tke-surface-constraint-failure-localization"),
        ("tke_surface_constraint_column_growth", "tke-surface-constraint-column-growth/result"),
        ("tke_interior_branch_decomposition", "tke-interior-branch-decomposition"),
        ("consistent_tke_reference", "consistent-tke-reference-verification"),
        ("consistent_tke_native_kernels", "consistent-tke-native-verification-current"),
        ("consistent_tke_stage_preflight", "consistent-tke-stage-native/result"),
        ("consistent_tke_stage", "consistent-tke-stage-native-current/result"),
        ("consistent_tke_stage_islands", "consistent-tke-stage-native-islands/result"),
        ("consistent_tke_full_step", "consistent-tke-full-step/result"),
        ("consistent_tke_native_gpu", "consistent-tke-native-verification-gpu"),
        ("consistent_tke_full_step_gpu", "consistent-tke-full-step-gpu/result"),
        ("consistent_tke_field_frontier", "consistent-tke-field-frontier/products"),
        ("consistent_tke_current_energy", "consistent-tke-current-energy/result"),
        ("consistent_tke_partial_work", "consistent-tke-partial-work-verification"),
        ("consistent_tke_current_annual_gpu", "consistent-tke-current-annual-gpu/result"),
        ("consistent_tke_current_long_gpu", "consistent-tke-current-long-gpu/result"),
        ("consistent_tke_solver_failure", "consistent-tke-solver-failure-recovery/result"),
        ("pressure_failure_matrix", "pressure-failure-matrix-audit/result"),
        ("pressure_fallback_regression_before", "pressure-fallback-regression-before"),
        ("pressure_fallback_regression_initial", "pressure-fallback-regression-current"),
        ("pressure_fallback_regression_verified", "pressure-fallback-regression-verified"),
        ("pressure_failure_native_cpu", "pressure-failure-native-cpu/result"),
        ("pressure_failure_native_gpu", "pressure-failure-native-gpu/result"),
        ("pressure_failure_step_replay", "pressure-failure-step-replay/result"),
        ("consistent_tke_pressure_fixed_annual_gpu", "consistent-tke-pressure-fixed-annual-gpu/result"),
        ("consistent_tke_pressure_fixed_long_gpu", "consistent-tke-pressure-fixed-long-gpu/result"),
        ("consistent_tke_pressure_fixed_column_growth", "consistent-tke-pressure-fixed-column-growth/result"),
        ("consistent_tke_convective_diffusivity", "consistent-tke-convective-diffusivity-audit"),
        ("consistent_tke_pressure_fixed_finer_gpu", "consistent-tke-pressure-fixed-finer-gpu/result"),
        ("consistent_tke_pressure_fixed_finer_small_gpu", "consistent-tke-pressure-fixed-finer-small-gpu/result"),
        ("consistent_tke_saved_pressure_accuracy", "consistent-tke-saved-pressure-accuracy"),
        ("consistent_tke_roundoff_segment", "consistent-tke-roundoff-segment-probe/result"),
        ("consistent_tke_roundoff_tangent", "consistent-tke-roundoff-tangent-probe/result"),
        ("pressure_lu_oracle_native", "pressure-lu-oracle-native-gpu/result"),
        ("pressure_lu_roundoff_segment", "pressure-lu-roundoff-segment/result"),
        ("consistent_tke_paired_observations", "consistent-tke-paired-observation-audit"),
        ("momentum_arithmetic", "momentum-arithmetic-audit"),
        ("hydrostatic_gradient_cpu", "hydrostatic-gradient-verification-cpu"),
        ("hydrostatic_gradient_gpu", "hydrostatic-gradient-stage-verification-gpu"),
        ("hydrostatic_gradient_caller", "hydrostatic-gradient-caller-verification/result"),
        ("hydrostatic_gradient_roundoff", "hydrostatic-gradient-roundoff-segment/result"),
        ("hydrostatic_gradient_local_ray", "hydrostatic-gradient-local-ray/result"),
        ("pressure_solver_native_gpu", "pressure-solver-native-regressions-gpu"),
        ("consistent_tke_transition_budget", "consistent-tke-transition-budget"),
        ("positive_tke_diffusion_reference", "positive-tke-diffusion-reference-verification"),
        ("positive_tke_diffusion_counterfactual", "positive-tke-diffusion-saved-transition"),
        ("positive_tke_diffusion_native_cpu", "positive-tke-diffusion-native-verification-cpu"),
        ("positive_tke_diffusion_native_gpu", "positive-tke-diffusion-native-verification-gpu"),
        ("positive_tke_diffusion_energy", "positive-tke-diffusion-stage/result"),
        ("positive_tke_diffusion_full_step", "positive-tke-diffusion-full-step-gpu/result"),
        ("positive_tke_diffusion_local_ray", "positive-tke-diffusion-local-ray/result"),
        ("positive_tke_diffusion_annual", "positive-tke-diffusion-annual-gpu/result"),
        ("positive_tke_diffusion_annual_finer", "positive-tke-diffusion-annual-finer/result"),
        ("positive_tke_diffusion_annual_resume", "positive-tke-diffusion-annual-resume/result"),
        ("positive_tke_diffusion_long", "positive-tke-diffusion-long-gpu/result"),
        ("positive_tke_diffusion_forward_comparison", "positive-tke-diffusion-forward-comparison"),
        ("positive_tke_ice_branch_recovery", "positive-tke-ice-branch-recovery/result"),
        ("positive_tke_diffusion_long_finer", "positive-tke-diffusion-long-finer/result"),
        ("positive_tke_diffusion_long_resume", "positive-tke-diffusion-long-resume/result"),
        ("positive_tke_diffusion_intermediate_pair", "positive-tke-diffusion-intermediate-pair/result"),
        ("positive_tke_diffusion_long_completion", "positive-tke-diffusion-long-completion/result"),
        ("positive_tke_diffusion_ten_year_adjoint", "positive-tke-diffusion-ten-year-adjoint/result"),
        ("positive_tke_diffusion_finite_updates", "positive-tke-diffusion-finite-updates/result"),
        (
            "positive_tke_diffusion_finite_update_mask_attribution",
            "positive-tke-diffusion-finite-update-mask-attribution/result",
        ),
        ("finite_scale_regressions", "finite-scale-regressions-current/result"),
        ("positive_tke_diffusion_finite_update_range", "positive-tke-diffusion-finite-update-range/result"),
        ("ten_year_checkpoint_cost", "ten-year-checkpoint-cost-audit"),
        ("positive_tke_stock_forward_validation", "positive-tke-stock-forward-validation/result"),
        ("positive_tke_stock_budget_verification", "positive-tke-stock-budget-verification"),
        ("public_tke_full_step_gpu", "positive-tke-public-full-step-gpu/result"),
        ("public_tke_annual_parity", "public-tke-annual-parity/result"),
        ("public_tke_mpi_initial", "public-tke-mpi-verification/result"),
        ("public_tke_mpi_single_wet_cell", "public-tke-mpi-verification-single-wet-cell/result"),
        ("public_tke_ocean_mpi_initial", "public-tke-ocean-mpi-verification/result"),
        ("public_tke_ocean_mpi_active_mixing", "public-tke-ocean-mpi-verification-active-mixing/result"),
        ("public_tke_ocean_mpi_runtime_parameter", "public-tke-ocean-mpi-verification-runtime-parameter/result"),
        ("public_tke_backend_initial", "public-tke-backend-parity/result"),
        ("public_tke_backend_native_grid", "public-tke-backend-parity-native-grid/result"),
        ("public_tke_regressions", "public-tke-regressions/result"),
        ("public_tke_jacobian_profile", "public-tke-jacobian-profile/result"),
        ("public_tke_perturbed_probe", "public-tke-perturbed-control-probe/result"),
        ("public_tke_perturbed_scale", "public-tke-perturbed-control-scale/result"),
        ("public_tke_perturbed_resume", "public-tke-perturbed-control-resume/result"),
        ("public_tke_perturbed_ice", "public-tke-perturbed-ice-recovery/result"),
        ("terminal_objective_scope", "terminal-objective-scope-audit"),
        ("public_tke_source_compatibility", "public-tke-source-compatibility"),
        ("public_tke_terminal_objective", "public-tke-terminal-objective/result"),
        ("terminal_feature_regressions", "terminal-feature-regressions/result"),
        ("terminal_feature_source_compatibility", "terminal-feature-source-compatibility"),
        ("public_tke_terminal_scale_audit", "public-tke-terminal-scale-audit/result"),
        ("terminal_feature_schedule_regressions", "terminal-feature-schedule-regressions/result"),
        ("terminal_feature_schedule_source_compatibility", "terminal-feature-schedule-source-compatibility"),
        ("terminal_objective_checkpoint_cost", "terminal-objective-checkpoint-cost"),
        ("terminal_feature_redundant_targeted_tests", "terminal-feature-redundant-targeted-tests"),
        ("public_tke_terminal_heat_first_step", "public-tke-terminal-heat-first-step/result"),
        ("public_tke_terminal_accepted_point", "public-tke-terminal-accepted-point/result"),
        ("public_tke_terminal_accepted_point_finer", "public-tke-terminal-accepted-point-finer/result"),
        ("public_tke_terminal_accepted_point_adjoint", "public-tke-terminal-accepted-point-adjoint/result"),
        ("terminal_overturning_scale_preflight", "terminal-overturning-scale-preflight"),
        ("public_tke_terminal_amoc_intermediate_scale", "public-tke-terminal-amoc-intermediate-scale/result"),
        ("public_tke_terminal_heat_second_step", "public-tke-terminal-heat-second-step/result"),
        ("public_tke_terminal_overturning_audit", "public-tke-terminal-overturning-audit/result"),
        ("public_tke_terminal_initial_jacobian", "public-tke-terminal-initial-jacobian/result"),
        ("public_tke_terminal_initial_scale_audit", "public-tke-terminal-initial-scale-audit/result"),
        ("public_tke_terminal_initial_optimization", "public-tke-terminal-initial-optimization/result"),
        ("public_tke_initial_selected_point_plateau", "public-tke-initial-selected-point-plateau/result"),
        ("public_tke_initial_selected_point_finer", "public-tke-initial-selected-point-finer/result"),
        ("initial_heat_optimization_verification", "initial-heat-optimization-verification-current"),
        ("public_tke_long_budget_validation", "public-tke-long-budget-validation"),
        ("public_tke_ten_year_forward_comparison_initial", "public-tke-ten-year-forward-comparison-guard"),
        ("public_tke_ten_year_forward_comparison_current", "public-tke-ten-year-forward-comparison-current/result"),
        ("chaotic_full_response_regressions", "chaotic-full-response-regressions/result"),
        ("chaotic_full_response", "chaotic-full-response/result"),
        ("chaotic_full_response_verification", "chaotic-full-response-verification"),
        ("public_tke_terminal_constraint_first_trial", "public-tke-terminal-constraint-first-trial/result"),
        ("public_tke_terminal_constraint_radial_witness", "public-tke-terminal-constraint-radial-witness/result"),
        ("public_tke_terminal_constraint_optimization", "public-tke-terminal-constraint-optimization/result"),
        ("public_tke_constraint_cost_start_plateau", "public-tke-constraint-cost-start-plateau/result"),
        ("public_tke_constraint_cost_start_finer", "public-tke-constraint-cost-start-finer/result"),
        ("public_tke_constraint_cost_start_bracket", "public-tke-constraint-cost-start-bracket/result"),
        ("public_tke_constraint_cost_start_tangent", "public-tke-constraint-cost-start-tangent/result"),
        ("public_tke_constraint_cost_start_last_scale", "public-tke-constraint-cost-start-last-scale/result"),
        ("constraint_cost_start_fields", "constraint-cost-start-field-verification"),
        ("constraint_cost_start_observation_precision", "constraint-cost-start-observation-precision"),
        ("constraint_prefix_replay", "constraint-prefix-replay"),
        ("constraint_completed_replay", "constraint-completed-replay"),
        ("public_tke_terminal_constraint_stopped", "public-tke-terminal-constraint-stopped/result"),
        ("public_tke_terminal_constraint_resume", "public-tke-terminal-constraint-resume/result"),
        ("constraint_resume_progress_diagnostics", "constraint-resume-progress-diagnostics/result"),
        ("public_tke_terminal_heat_optimization", "public-tke-terminal-heat-optimization/result"),
        ("checkpoint_bulk_transfer_pilot_gpu", "checkpoint-bulk-transfer-pilot-gpu/result"),
        ("checkpoint_bulk_native_adjoint_gpu", "checkpoint-bulk-native-adjoint-gpu/result"),
        ("checkpoint_bulk_production_verification", "checkpoint-bulk-production-verification/result"),
        ("checkpoint_bulk_production_verification_focused", "checkpoint-bulk-production-verification-focused/result"),
        ("gpu_default_allocator_limit", "gpu-default-allocator-limit"),
        ("annual_product_input_resolution", "annual-product-input-resolution"),
        ("global_equilibrium_saved_product_audit_gpu", "global-equilibrium-saved-product-audit-gpu/result"),
        ("global_fine_checkpoint_vjp_gpu_expanded_allocator", "global-fine-checkpoint-vjp-gpu-expanded-allocator/result"),
        ("global_fine_checkpoint_pullback_audit_gpu", "global-fine-checkpoint-pullback-audit-gpu/result"),
        ("global_equilibrium_polynomial_correction_gpu", "global-equilibrium-polynomial-correction-gpu/result"),
        ("checkpoint_bulk_mpi_verification", "checkpoint-bulk-mpi-verification/result"),
        ("observation_trajectory_finite_update_scales", "observation-trajectory-finite-update-scales/result"),
        ("nonintrusive_shadowing_comparison", "nonintrusive-shadowing-comparison/result"),
        ("nonintrusive_shadowing_verification", "nonintrusive-shadowing-verification"),
        ("nonintrusive_shadowing_format_compatibility", "nonintrusive-shadowing-format-compatibility"),
        ("terminal_heat_completed_replay", "terminal-heat-completed-replay"),
        ("constrained_final_kkt_independent", "constrained-final-kkt-independent"),
        ("global_equilibrium_polynomial_helper_verification", "global-equilibrium-polynomial-correction-helper-verification"),
        ("global_seasonal_monthly_stationarity_gpu", "global-seasonal-monthly-stationarity-gpu/result"),
        ("current_global_source_compatibility", "current-global-source-compatibility"),
        (
            "observation_trajectory_finite_update_smaller_scales",
            "observation-trajectory-finite-update-smaller-scales/result",
        ),
        ("observation_profile_scale_verification", "observation-profile-scale-verification"),
        ("global_equilibrium_polynomial_refinement_gpu", "global-equilibrium-polynomial-refinement-gpu/result"),
        ("global_annual_forward_reproducibility_gpu", "global-annual-forward-reproducibility-gpu/result"),
        ("global_forward_determinism_baseline", "global-forward-determinism-baseline/result"),
        ("global_forward_determinism_deterministic", "global-forward-determinism-deterministic/result"),
        ("gpu_determinism_verification", "gpu-determinism-verification"),
        ("global_seasonal_monthly_deterministic_gpu", "global-seasonal-monthly-deterministic-gpu/result"),
        ("global_equilibrium_polynomial_deterministic_gpu", "global-equilibrium-polynomial-deterministic-gpu/result"),
        ("deterministic_monthly_sampling_verification", "deterministic-monthly-sampling-verification"),
        (
            "global_equilibrium_forward_preparation_deterministic_gpu",
            "global-equilibrium-forward-preparation-deterministic-gpu/result",
        ),
        ("equilibrium_forward_preparation_verification", "equilibrium-forward-preparation-verification"),
        ("global_equilibrium_prepared_linear_gpu", "global-equilibrium-prepared-linear-gpu/result"),
        ("prepared_linear_verification", "prepared-linear-verification"),
        ("geometry_grid_control_topology", "geometry-grid-control-topology/result"),
        ("geometry_grid_control_topology_verified", "geometry-grid-control-topology-verified/result"),
        ("geometry_grid_initial_product", "geometry-grid-initial-product/result"),
        ("geometry_initial_product_verification", "geometry-initial-product-verification"),
        ("geometry_refined_bottom_survey", "geometry-refined-bottom-survey"),
        ("refined_bottom_native_grid_verification", "refined-bottom-native-grid-verification"),
        ("geometry_refined_initial_product_gpu", "geometry-refined-initial-product-gpu/result"),
        ("geometry_refined_initial_product_gpu_guard", "geometry-refined-initial-product-gpu-guard"),
        ("geometry_refined_initial_product_resume_gpu", "geometry-refined-initial-product-resume-gpu/result"),
        ("refined_initial_product_verification", "refined-initial-product-verification"),
        ("refined_initial_diagnostic_analysis", "refined-initial-diagnostic-analysis"),
        ("geometry_trajectory_grid_audit_deterministic_gpu", "geometry-trajectory-grid-audit-deterministic-gpu/result"),
        ("geometry_trajectory_grid_audit_deterministic_gpu_guard", "geometry-trajectory-grid-audit-deterministic-gpu-guard"),
        ("geometry_grid_gpu_finer_window", "geometry-grid-gpu-finer-window/result"),
        ("geometry_gpu_grid_audit_verification", "geometry-gpu-grid-audit-verification"),
        ("geometry_gpu_configured_gate_replay", "geometry-gpu-configured-gate-replay"),
        ("geometry_trajectory_deterministic_gpu_complete", "geometry-trajectory-deterministic-gpu-complete/result"),
        ("geometry_trajectory_deterministic_gpu_execution", "geometry-trajectory-deterministic-gpu-complete/execution"),
        ("geometry_trajectory_deterministic_gpu_complete_guard", "geometry-trajectory-deterministic-gpu-complete-guard"),
        ("geometry_trajectory_deterministic_gpu_ram1", "geometry-trajectory-deterministic-gpu-ram1/result"),
        ("geometry_trajectory_deterministic_gpu_ram1_progress", "geometry-trajectory-deterministic-gpu-ram1/progress"),
        ("geometry_trajectory_deterministic_gpu_ram1_guard", "geometry-trajectory-deterministic-gpu-ram1-guard"),
        ("geometry_coarse_adjoint_serial_compile_gpu", "geometry-coarse-adjoint-serial-compile-gpu/result"),
        ("geometry_coarse_adjoint_serial_compile_gpu_guard", "geometry-coarse-adjoint-serial-compile-gpu-guard"),
        ("geometry_trajectory_deterministic_gpu_serial_compile", "geometry-trajectory-deterministic-gpu-serial-compile/result"),
        ("geometry_trajectory_deterministic_gpu_serial_compile_progress", "geometry-trajectory-deterministic-gpu-serial-compile/progress"),
        ("geometry_trajectory_deterministic_gpu_serial_compile_guard", "geometry-trajectory-deterministic-gpu-serial-compile-guard"),
        ("geometry_inverse_transpose_localization_gpu", "geometry-inverse-transpose-localization-gpu/result"),
        ("geometry_inverse_transpose_contractions", "geometry-inverse-transpose-contractions"),
        ("geometry_inverse_transpose_evidence", "geometry-inverse-transpose-evidence"),
        ("geometry_native_step_transpose_modes_gpu", "geometry-native-step-transpose-modes-gpu/result"),
        ("geometry_step_transpose_admission", "geometry-step-transpose-admission"),
        ("geometry_step_transpose_admission_recovery_oct26", "geometry-step-transpose-admission-recovery-oct26"),
        ("geometry_step_transpose_admission_oct26", "geometry-step-transpose-admission-oct26"),
        ("geometry_pressure_operator_conditioning", "geometry-pressure-operator-conditioning"),
        ("geometry_pressure_isolation_verification", "geometry-pressure-isolation-verification"),
        ("geometry_pressure_coefficient_tests", "geometry-pressure-coefficient-tests"),
        ("geometry_pressure_coefficient_tests_guard", "geometry-pressure-coefficient-tests-guard"),
        ("geometry_pressure_coefficient_eager_tests", "geometry-pressure-coefficient-eager-tests"),
        ("geometry_pressure_coefficient_eager_tests_guard", "geometry-pressure-coefficient-eager-tests-guard"),
        ("geometry_pressure_coefficient_eager_remaining_tests", "geometry-pressure-coefficient-eager-remaining-tests"),
        ("geometry_pressure_coefficient_eager_remaining_tests_guard", "geometry-pressure-coefficient-eager-remaining-tests-guard"),
        ("geometry_pressure_coefficient_compiled_tests", "geometry-pressure-coefficient-compiled-tests"),
        ("geometry_pressure_coefficient_compiled_tests_guard", "geometry-pressure-coefficient-compiled-tests-guard"),
        ("geometry_pressure_coefficient_gpu_tests", "geometry-pressure-coefficient-gpu-tests/result"),
        ("geometry_pressure_coefficient_gpu_tests_guard", "geometry-pressure-coefficient-gpu-tests-guard"),
        ("geometry_pressure_coefficient_gpu_tests_corrected", "geometry-pressure-coefficient-gpu-tests-corrected/result"),
        ("geometry_pressure_coefficient_gpu_tests_corrected_guard", "geometry-pressure-coefficient-gpu-tests-corrected-guard"),
        ("geometry_native_pressure_transpose_gpu", "geometry-native-pressure-transpose-gpu/result"),
        ("geometry_native_pressure_transpose_gpu_guard", "geometry-native-pressure-transpose-gpu-guard"),
        ("geometry_native_pressure_capture_gpu", "geometry-native-pressure-capture-gpu/result"),
        ("geometry_native_pressure_capture_gpu_guard", "geometry-native-pressure-capture-gpu-guard"),
        ("geometry_native_pressure_actual_problem_gpu", "geometry-native-pressure-actual-problem-gpu/result"),
        ("geometry_native_pressure_actual_problem_gpu_guard", "geometry-native-pressure-actual-problem-gpu-guard"),
        ("geometry_native_step_jvp_primal_gpu", "geometry-native-step-jvp-primal-gpu/result"),
        ("geometry_native_step_jvp_primal_gpu_guard", "geometry-native-step-jvp-primal-gpu-guard"),
        ("geometry_native_step_checkpoint_reverse_gpu", "geometry-native-step-checkpoint-reverse-gpu/result"),
        ("geometry_native_step_checkpoint_reverse_gpu_guard", "geometry-native-step-checkpoint-reverse-gpu-guard"),
        ("geometry_gpu_pressure_jvp_verification", "geometry-gpu-pressure-jvp-verification"),
        ("geometry_native_step_host_pullback_gpu", "geometry-native-step-host-pullback-gpu/result"),
        ("geometry_native_step_host_pullback_gpu_guard", "geometry-native-step-host-pullback-gpu-guard"),
        ("geometry_native_step_host_pullback_released_gpu", "geometry-native-step-host-pullback-released-gpu/result"),
        ("geometry_native_step_host_pullback_released_gpu_guard", "geometry-native-step-host-pullback-released-gpu-guard"),
        ("geometry_native_neutral_transpose_gpu", "geometry-native-neutral-transpose-gpu/result"),
        ("geometry_native_neutral_transpose_gpu_guard", "geometry-native-neutral-transpose-gpu-guard"),
        ("geometry_native_stage_capture_gpu", "geometry-native-stage-capture-gpu/result"),
        ("geometry_native_stage_capture_gpu_guard", "geometry-native-stage-capture-gpu-guard"),
        ("geometry_native_stage_capture_corrected_gpu", "geometry-native-stage-capture-corrected-gpu/result"),
        ("geometry_native_stage_capture_corrected_gpu_guard", "geometry-native-stage-capture-corrected-gpu-guard"),
        ("geometry_native_stage_capture_corrected_gpu_guard_v2", "geometry-native-stage-capture-corrected-gpu-guard-v2"),
        ("geometry_native_stage_capture_compact_gpu", "geometry-native-stage-capture-compact-gpu/result"),
        ("geometry_native_stage_capture_compact_gpu_guard", "geometry-native-stage-capture-compact-gpu-guard"),
        ("geometry_native_stage_callback_gpu", "geometry-native-stage-callback-gpu/result"),
        ("geometry_native_stage_callback_gpu_guard", "geometry-native-stage-callback-gpu-guard"),
        ("geometry_stage_callback_difference", "geometry-stage-callback-difference"),
        ("geometry_native_step_checkpoint_reverse_reserve_gpu", "geometry-native-step-checkpoint-reverse-reserve-gpu/result"),
        ("geometry_native_step_checkpoint_reverse_reserve_gpu_guard", "geometry-native-step-checkpoint-reverse-reserve-gpu-guard"),
        ("geometry_native_step_visible_reverse_gpu", "geometry-native-step-visible-reverse-gpu/result"),
        ("geometry_native_step_visible_reverse_gpu_guard", "geometry-native-step-visible-reverse-gpu-guard"),
        ("geometry_native_step_finite_difference_gpu", "geometry-native-step-finite-difference-gpu/result"),
        ("geometry_native_step_finite_difference_gpu_guard", "geometry-native-step-finite-difference-gpu-guard"),
        ("geometry_one_step_transpose_verification", "geometry-one-step-transpose-verification"),
        ("pressure_solve_observer_smoke", "pressure-solve-observer-smoke/result"),
        ("pressure_solve_observer_smoke_guard", "pressure-solve-observer-smoke-guard"),
        ("geometry_native_pressure_reverse_observer_gpu", "geometry-native-pressure-reverse-observer-gpu/result"),
        ("geometry_native_pressure_reverse_observer_gpu_guard", "geometry-native-pressure-reverse-observer-gpu-guard"),
        ("pressure_accuracy_regression", "pressure-accuracy-regression/result"),
        ("pressure_accuracy_regression_guard", "pressure-accuracy-regression-guard"),
        ("geometry_native_step_pressure_accuracy_jvp_gpu", "geometry-native-step-pressure-accuracy-jvp-gpu/result"),
        ("geometry_native_step_pressure_accuracy_jvp_gpu_guard", "geometry-native-step-pressure-accuracy-jvp-gpu-guard"),
        ("geometry_native_step_pressure_accuracy_reverse_gpu", "geometry-native-step-pressure-accuracy-reverse-gpu/result"),
        ("geometry_native_step_pressure_accuracy_reverse_gpu_guard", "geometry-native-step-pressure-accuracy-reverse-gpu-guard"),
        ("geometry_native_step_pressure_accuracy_ordinary_gpu", "geometry-native-step-pressure-accuracy-ordinary-gpu/result"),
        ("geometry_native_step_pressure_accuracy_ordinary_gpu_guard", "geometry-native-step-pressure-accuracy-ordinary-gpu-guard"),
        ("geometry_native_step_pressure_accuracy_jvp_split_gpu", "geometry-native-step-pressure-accuracy-jvp-split-gpu/result"),
        ("geometry_native_step_pressure_accuracy_jvp_split_gpu_guard", "geometry-native-step-pressure-accuracy-jvp-split-gpu-guard"),
        ("geometry_native_step_pressure_accuracy_reverse_split_gpu", "geometry-native-step-pressure-accuracy-reverse-split-gpu/result"),
        ("geometry_native_step_pressure_accuracy_reverse_split_gpu_guard", "geometry-native-step-pressure-accuracy-reverse-split-gpu-guard"),
        ("geometry_native_step_pressure_accuracy_reverse_contracted_gpu", "geometry-native-step-pressure-accuracy-reverse-contracted-gpu/result"),
        ("geometry_native_step_pressure_accuracy_reverse_contracted_gpu_guard", "geometry-native-step-pressure-accuracy-reverse-contracted-gpu-guard"),
        ("geometry_pressure_accuracy_verification", "geometry-pressure-accuracy-verification"),
        ("pressure_sparse_lu_smoke", "pressure-sparse-lu-smoke/result"),
        ("pressure_sparse_lu_smoke_guard", "pressure-sparse-lu-smoke-guard"),
        ("geometry_native_step_pressure_lu_jvp_gpu", "geometry-native-step-pressure-lu-jvp-gpu/result"),
        ("geometry_native_step_pressure_lu_jvp_gpu_guard", "geometry-native-step-pressure-lu-jvp-gpu-guard"),
        ("geometry_native_step_pressure_lu_reverse_gpu", "geometry-native-step-pressure-lu-reverse-gpu/result"),
        ("geometry_native_step_pressure_lu_reverse_gpu_guard", "geometry-native-step-pressure-lu-reverse-gpu-guard"),
        ("geometry_pressure_lu_verification", "geometry-pressure-lu-verification"),
        ("geometry_pressure_probes_admission_handoff_oct26", "geometry-pressure-probes-admission-handoff-oct26"),
        ("geometry_pressure_probes_admission_oct26", "geometry-pressure-probes-admission-oct26"),
        ("geometry_native_step_pressure_lu_reverse_admitted_gpu", "geometry-native-step-pressure-lu-reverse-admitted-gpu/result"),
        ("geometry_native_step_pressure_lu_reverse_admitted_gpu_guard", "geometry-native-step-pressure-lu-reverse-admitted-gpu-guard"),
        ("geometry_native_initial_snapshot_gpu", "geometry-native-initial-snapshot-gpu/result"),
        ("geometry_native_initial_snapshot_gpu_guard", "geometry-native-initial-snapshot-gpu-guard"),
        ("geometry_native_step_backend_opt0_jvp_gpu", "geometry-native-step-backend-opt0-jvp-gpu/result"),
        ("geometry_native_step_backend_opt0_jvp_gpu_guard", "geometry-native-step-backend-opt0-jvp-gpu-guard"),
        ("geometry_native_step_backend_opt0_reverse_gpu", "geometry-native-step-backend-opt0-reverse-gpu/result"),
        ("geometry_native_step_backend_opt0_reverse_gpu_guard", "geometry-native-step-backend-opt0-reverse-gpu-guard"),
        ("geometry_native_step_input_fields_gpu", "geometry-native-step-input-fields-gpu/result"),
        ("geometry_native_step_input_fields_gpu_guard", "geometry-native-step-input-fields-gpu-guard"),
        ("geometry_native_step_salt_localization_gpu", "geometry-native-step-salt-localization-gpu/result"),
        ("geometry_native_step_salt_localization_gpu_guard", "geometry-native-step-salt-localization-gpu-guard"),
        ("geometry_native_step_salt_localization_unique_gpu", "geometry-native-step-salt-localization-unique-gpu/result"),
        ("geometry_native_step_salt_localization_unique_gpu_guard", "geometry-native-step-salt-localization-unique-gpu-guard"),
        ("geometry_native_step_salt_cell_finite_difference_gpu", "geometry-native-step-salt-cell-finite-difference-gpu/result"),
        ("geometry_native_step_salt_cell_finite_difference_gpu_guard", "geometry-native-step-salt-cell-finite-difference-gpu-guard"),
        ("geometry_native_step_salt_only_reverse_gpu", "geometry-native-step-salt-only-reverse-gpu/result"),
        ("geometry_native_step_salt_only_reverse_gpu_guard", "geometry-native-step-salt-only-reverse-gpu-guard"),
        ("geometry_native_post_momentum_capture_gpu", "geometry-native-post-momentum-capture-gpu/result"),
        ("geometry_native_post_momentum_capture_gpu_guard", "geometry-native-post-momentum-capture-gpu-guard"),
        ("geometry_native_thermo_suffix_salt_gpu", "geometry-native-thermo-suffix-salt-gpu/result"),
        ("geometry_native_thermo_suffix_salt_gpu_guard", "geometry-native-thermo-suffix-salt-gpu-guard"),
        ("geometry_native_thermo_suffix_propagated_salt_gpu", "geometry-native-thermo-suffix-propagated-salt-gpu/result"),
        ("geometry_native_thermo_suffix_propagated_salt_gpu_guard", "geometry-native-thermo-suffix-propagated-salt-gpu-guard"),
        ("geometry_native_thermo_suffix_salt_reverse_released_gpu", "geometry-native-thermo-suffix-salt-reverse-released-gpu/result"),
        ("geometry_native_thermo_suffix_salt_reverse_released_gpu_guard", "geometry-native-thermo-suffix-salt-reverse-released-gpu-guard"),
        ("geometry_salt_cell_verification", "geometry-salt-cell-verification"),
        ("geometry_suffix_reverse_verification", "geometry-suffix-reverse-verification"),
        ("geometry_native_step_no_remat_jvp_gpu", "geometry-native-step-no-remat-jvp-gpu/result"),
        ("geometry_native_step_no_remat_jvp_gpu_guard", "geometry-native-step-no-remat-jvp-gpu-guard"),
        ("geometry_native_step_no_remat_reverse_gpu", "geometry-native-step-no-remat-reverse-gpu/result"),
        ("geometry_native_step_no_remat_reverse_gpu_guard", "geometry-native-step-no-remat-reverse-gpu-guard"),
        ("geometry_no_remat_verification", "geometry-no-remat-verification"),
        ("geometry_native_step_salt_only_reverse_released_gpu", "geometry-native-step-salt-only-reverse-released-gpu/result"),
        ("geometry_native_step_salt_only_reverse_released_gpu_guard", "geometry-native-step-salt-only-reverse-released-gpu-guard"),
        ("geometry_native_step_visible_reverse_released_gpu", "geometry-native-step-visible-reverse-released-gpu/result"),
        ("geometry_native_step_visible_reverse_released_gpu_guard", "geometry-native-step-visible-reverse-released-gpu-guard"),
        ("geometry_native_step_full_scalar_reverse_gpu", "geometry-native-step-full-scalar-reverse-gpu/result"),
        ("geometry_native_step_full_scalar_reverse_gpu_guard", "geometry-native-step-full-scalar-reverse-gpu-guard"),
        ("geometry_native_step_active_inputs_gpu", "geometry-native-step-active-inputs-gpu/result"),
        ("geometry_native_step_active_inputs_gpu_guard", "geometry-native-step-active-inputs-gpu-guard"),
        ("geometry_native_step_salt_parameters_gpu", "geometry-native-step-salt-parameters-gpu/result"),
        ("geometry_native_step_salt_parameters_gpu_guard", "geometry-native-step-salt-parameters-gpu-guard"),
        ("geometry_reverse_interfaces_verification", "geometry-reverse-interfaces-verification"),
        ("geometry_native_step_tracers_parameters_gpu", "geometry-native-step-tracers-parameters-gpu/result"),
        ("geometry_native_step_full_scalar_salt_output_gpu", "geometry-native-step-full-scalar-salt-output-gpu/result"),
        ("geometry_native_step_backend_opt0_reverse_released_gpu", "geometry-native-step-backend-opt0-reverse-released-gpu/result"),
        ("geometry_backend_execution_verification", "geometry-backend-execution-verification"),
        ("tke_admissibility_reconstruction", "tke-admissibility-reconstruction"),
        ("global_sampling_reconstruction", "global-sampling-reconstruction"),
        ("passage_native_preflight", "passage-native-preflight-v1/result"),
        ("passage_native_preflight_guard", "passage-native-preflight-v1-guard"),
        ("passage_whole_forward", "passage-whole-forward-v1/result"),
        ("passage_whole_forward_guard", "passage-whole-forward-v1-guard"),
        ("passage_rest_diagnosis", "passage-rest-diagnosis-v1/result"),
        ("passage_rest_diagnosis_guard", "passage-rest-diagnosis-v1-guard"),
        ("passage_native_verification", "passage-native-verification"),
        ("geometry_numpy_history_probe", "geometry-numpy-history-probe/result"),
        ("geometry_numpy_history_probe_guard", "geometry-numpy-history-probe-guard"),
        ("geometry_numpy_history_preparation_profile", "geometry-numpy-history-preparation-profile/result"),
        ("geometry_numpy_history_metadata_isolated", "geometry-numpy-history-metadata-isolated-probe/result"),
        ("geometry_numpy_history_metadata_isolated_guard", "geometry-numpy-history-metadata-isolated-probe-guard"),
        ("geometry_numpy_history_metadata_isolated_v2", "geometry-numpy-history-metadata-isolated-v2-probe/result"),
        ("geometry_numpy_history_metadata_isolated_v2_guard", "geometry-numpy-history-metadata-isolated-v2-probe-guard"),
        ("geometry_history_boundary_reconstruction", "geometry-history-boundary-reconstruction"),
        ("geometry_history_probe_verification", "geometry-history-probe-verification"),
        ("geometry_backend_composition", "geometry-inverse-backend-opt0-composition-gpu/result"),
        ("geometry_backend_composition_guard", "geometry-inverse-backend-opt0-composition-gpu-guard"),
        ("geometry_backend_composition_verification", "geometry-backend-composition-verification"),
        ("geometry_seed_partition", "geometry-native-seed-partition-gpu/result"),
        ("geometry_seed_partition_guard", "geometry-native-seed-partition-gpu-guard"),
        ("geometry_seed_partition_verification", "geometry-seed-partition-verification"),
        ("geometry_mixing_reduction", "geometry-native-mixing-reduction-gpu/result"),
        ("geometry_mixing_reduction_guard", "geometry-native-mixing-reduction-gpu-guard"),
        ("geometry_transpose_barrier_error", "geometry-native-step-transpose-barrier-gpu/result"),
        ("geometry_transpose_barrier_error_guard", "geometry-native-step-transpose-barrier-gpu-guard"),
        ("geometry_transpose_barrier_v2", "geometry-native-step-transpose-barrier-v2-gpu/result"),
        ("geometry_transpose_barrier_v2_guard", "geometry-native-step-transpose-barrier-v2-gpu-guard"),
        ("geometry_transpose_observer", "geometry-native-step-transpose-observer-gpu/result"),
        ("geometry_transpose_observer_guard", "geometry-native-step-transpose-observer-gpu-guard"),
        ("geometry_transpose_observer_verification", "geometry-transpose-observer-verification"),
        ("geometry_coefficient_replay_reconstruction", "geometry-coefficient-replay-reconstruction"),
        ("geometry_mixing_construction_reduction", "geometry-native-mixing-construction-reduction-gpu/result"),
        ("geometry_mixing_construction_reduction_guard", "geometry-native-mixing-construction-reduction-gpu-guard"),
        ("geometry_redi_observer", "geometry-native-step-redi-observer-gpu/result"),
        ("geometry_redi_observer_guard", "geometry-native-step-redi-observer-gpu-guard"),
        ("geometry_redi_observer_verification", "geometry-redi-observer-verification"),
        ("geometry_redi_sum_barrier", "geometry-native-step-redi-sum-barrier-gpu/result"),
        ("geometry_redi_sum_barrier_guard", "geometry-native-step-redi-sum-barrier-gpu-guard"),
        ("geometry_llvm_expensive_disabled", "geometry-native-step-llvm-expensive-disabled-gpu/result"),
        ("geometry_llvm_expensive_disabled_guard", "geometry-native-step-llvm-expensive-disabled-gpu-guard"),
        ("geometry_selective_reverse", "geometry-native-step-selective-backend-opt0-gpu/result"),
        ("geometry_selective_reverse_guard", "geometry-native-step-selective-backend-opt0-gpu-guard"),
        ("geometry_selective_composition", "geometry-inverse-selective-backend-opt0-composition-gpu/result"),
        ("geometry_selective_composition_guard", "geometry-inverse-selective-backend-opt0-composition-gpu-guard"),
        ("geometry_selective_composition_verification", "geometry-selective-composition-verification"),
        ("native_reverse_regression_negative", "native-reverse-regression-original/result"),
        ("native_reverse_regression_negative_guard", "native-reverse-regression-original-guard"),
        ("native_reverse_api_acceptance", "native-reverse-api-acceptance"),
        ("native_reverse_api_source_compatibility", "native-reverse-api-source-compatibility-v2"),
        ("checkpoint_device_memory_verification", "checkpoint-device-memory-verification"),
        ("geometry_device_checkpoint_composition", "geometry-inverse-device-checkpoint-composition-gpu/result"),
        ("geometry_device_checkpoint_composition_guard", "geometry-inverse-device-checkpoint-composition-gpu-guard"),
        ("geometry_device_checkpoint_verification", "geometry-device-checkpoint-verification"),
        ("device_checkpoint_api_source_compatibility", "device-checkpoint-api-source-compatibility"),
        ("device_checkpoint_api_acceptance", "device-checkpoint-api-acceptance"),
        ("device_api_regressions_guard", "device-api-regressions-guard"),
        ("geometry_public_device_composition", "geometry-inverse-public-device-checkpoint-composition-gpu/result"),
        ("geometry_public_device_composition_guard", "geometry-inverse-public-device-checkpoint-composition-gpu-guard"),
        ("geometry_public_device_verification", "geometry-public-device-checkpoint-verification"),
        ("annual_physics_screen", "annual-physics-screen"),
        ("noisy_annual_preflight", "noisy-annual-fixed-preflight-gpu/result"),
        ("noisy_annual_preflight_guard", "noisy-annual-fixed-preflight-gpu-guard"),
        ("noisy_annual_preflight_verification", "noisy-annual-preflight-verification"),
        ("noisy_annual_scale_probe", "noisy-annual-fixed-scale-probe-gpu/result"),
        ("noisy_annual_scale_probe_guard", "noisy-annual-fixed-scale-probe-gpu-guard"),
        ("noisy_annual_scale_verification", "noisy-annual-scale-verification"),
        ("checkpoint_bulk_store_smoke", "checkpoint-bulk-store-smoke/result"),
        ("global_fine_checkpoint_vjp_gpu_current", "global-fine-checkpoint-vjp-gpu-current/result"),
        ("global_seasonal_prepared_product_audit_gpu", "global-seasonal-prepared-product-audit-gpu/result"),
        ("constraint_value_gradient_initial", "constraint-value-gradient-regressions-guard"),
        ("constraint_value_gradient_verified", "constraint-value-gradient-verified/result"),
        ("statistics_observation_ensemble_plan", "statistics-observation-ensemble-plan"),
        ("statistics_observation_ensemble_profile_initial", "statistics-observation-ensemble-profile/result"),
        (
            "statistics_observation_ensemble_profile_thresholds",
            "statistics-observation-ensemble-profile-thresholds/result",
        ),
        ("statistics_observation_evidence_initial", "statistics-observation-evidence-regressions/result"),
        ("statistics_observation_evidence_verified", "statistics-observation-evidence-verified/result"),
        ("statistics_observation_evidence_current", "statistics-observation-evidence-current/result"),
        ("statistics_observation_ensemble_completion", "statistics-observation-ensemble-completion/result"),
        ("statistics_observation_ensemble_verification", "statistics-observation-ensemble-verification"),
        ("pressure_solver_native_regressions", "pressure-solver-native-regressions-guard"),
        ("pressure_solver_small_native_regressions", "pressure-solver-small-native-regressions/result"),
        (
            "aligned_equilibrium_progress",
            (
                "aligned-equilibrium-progress-current"
                if (root / "optimization-continuation/aligned-equilibrium-progress-current.json").exists()
                else "aligned-equilibrium-progress"
            ),
        ),
    ):
        relative = f"optimization-continuation/{name}.json"
        if (root / relative).exists():
            measurement, reference = read_evidence(root, relative)
            details = {name: value for name, value in measurement.items() if name != "producer"}
            if "evidence" in details:
                details["input_evidence"] = details.pop("evidence")
            report[key] = dict(evidence=reference, **details)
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
