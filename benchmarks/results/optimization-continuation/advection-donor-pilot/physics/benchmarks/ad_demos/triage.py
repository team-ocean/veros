"""Audit preserved optimization evidence without repeating ocean integrations."""

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from .matrix import CASES


def read_evidence(root, relative):
    path = root / relative
    report = json.loads(path.read_text())
    return report, dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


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
                        evidence=[reference, *exclusion["evidence"]],
                        scope="Forced dissipative basin study; stable periodic invariant statistics.",
                    )
                )
                continue
            missing = sorted(set(case.requirements) - methods)
            rows.append(
                dict(
                    case=name,
                    outcome="missing_interface" if missing else "unverified_configuration",
                    missing_methods=missing,
                    evidence=[],
                )
            )
            continue
        if case.task == "closure":
            relative = f"optimization-m2/analytic-reference-verification/{name}.json"
            if case.response == "equilibrium":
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
    )
    if (root / "optimization-triage/incoming-secant.json").exists():
        segment, reference = read_evidence(root, "optimization-triage/incoming-secant.json")
        report["long_response"]["incoming_secant_experiment"] = dict(
            evidence=reference, status=segment["status"], measurements=segment.get("measurements", [])
        )
    import numpy as np

    closure, reference = read_evidence(root, "optimization-m2/analytic-reference-verification/closure_local.json")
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
    # Sum each recorded guarded worker once. Never sum nested summary copies.
    workers, identities = {}, {}
    for path in sorted(root.glob("optimization-*/**/*.json")):
        item = json.loads(path.read_text())
        if not isinstance(item, dict):
            continue
        budget = item.get("resource_budget", {})
        if "seconds" in budget and ("provenance" in item or "demo" in item):
            identity = json.dumps(
                {
                    key: item.get(key)
                    for key in ("resource_budget", "measured_utc", "probe_source_sha256", "provenance")
                },
                sort_keys=True,
            )
            if identity in identities:
                workers[identities[identity]]["copies"].append(str(path))
            else:
                identities[identity] = str(path)
                workers[str(path)] = dict(seconds=budget["seconds"], status=item.get("status"), copies=[])
    report["cost"] = dict(
        recorded_worker_hours=sum(item["seconds"] for item in workers.values()) / 3600,
        workers=workers,
        scope="Sum of retained guarded worker elapsed times, including failed attempts. Not elapsed project time, CPU/GPU hours, energy, money, or a complete execution ledger.",
    )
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
