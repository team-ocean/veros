"""Validate nonzero full chaotic responses against independent forward ensembles."""

from pathlib import Path
import hashlib
import importlib.metadata
import json
import time
import traceback

import numpy as np

from benchmarks.ad_demos.chaotic_response import (
    expanding_density_response,
    expanding_shadowing_response,
    expanding_stationary_observations,
)

root = Path(__file__).resolve().parent
parents = [
    root / "chaotic-full-response-regressions/result.json",
    root.parent / "optimization-m1/statistical-feasibility-segmented/statistics.json",
]
regression, earlier = [json.loads(path.read_text()) for path in parents]
assert regression["status"] == "passed" and all(item["passed"] for item in earlier["checks"])
for name, digest in regression["source_sha256"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
directory = root / "chaotic-full-response"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
report = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in parents],
    source_sha256={
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
        for name in (
            "benchmarks/ad_demos/chaotic_response.py",
            "benchmarks/ad_demos/feasibility.py",
            "test/chaotic_response_test.py",
        )
    },
    versions={name: importlib.metadata.version(name) for name in ("numpy", "scipy")},
    map="2*x + a*sin(2*pi*h*x)/(2*pi), modulo one",
    harmonics=[1, 2, 4],
    observables=[1, 2, 4],
    checks=[],
    density=[],
    shadowing=[],
    ensembles=[],
    references=[
        dict(
            title="Linear response, or else",
            author="Viviane Baladi",
            year=2014,
            url="https://www.imj-prg.fr/wp-content/uploads/2020/prix/baladi2014.pdf",
            scope="Transfer-operator formulation. Harmonic formulas below are derived for this benchmark.",
        )
    ],
    scope="One-dimensional uniformly expanding-map benchmark. Validate the full invariant-density "
    "tangent and adjoint, including responses absent from bounded shadowing, with analytic "
    "values, nonlinear invariant-density references and independent ordinary forward ensembles. "
    "This is neither an ocean NILSS/NILSAS implementation nor selection of an ocean estimator.",
    ocean_steps=0,
    completed_ocean_case=False,
)
arrays = {}


def save():
    report["seconds"] = time.perf_counter() - started
    output.write_text(json.dumps(report, indent=2) + "\n")


def check(name, passed, **detail):
    report["checks"].append(dict(name=name, passed=bool(passed), detail=detail))
    save()
    assert passed, (name, detail)


save()
try:
    exact = np.array([[0, -0.5, -1], [0, 0, -1], [0, 0, 0]])
    for size in (64, 128, 256):
        result = expanding_density_response(size)
        for name in ("density", "source", "gradient", "adjoint_gradient"):
            arrays[f"density_{size}_{name}"] = result[name]
        row = {name: value for name, value in result.items() if not isinstance(value, np.ndarray)}
        row["gradient"] = result["gradient"].tolist()
        report["density"].append(row)
        check(
            "full analytic density response", np.allclose(result["gradient"], exact, rtol=1e-12, atol=1e-12), size=size
        )
        check("full density adjoint", np.allclose(result["adjoint_gradient"], exact, rtol=1e-12, atol=1e-12), size=size)
        check(
            "normalized native density equations",
            max(result[name] for name in ("residual", "adjoint_residual", "mass_error", "source_mass_error")) < 1e-12,
            size=size,
        )
    for length in (4096, 16384, 65536):
        result = expanding_shadowing_response(length)
        for name in ("gradient", "adjoint_gradient"):
            arrays[f"shadowing_{length}_{name}"] = result[name]
        row = {name: value.tolist() if isinstance(value, np.ndarray) else value for name, value in result.items()}
        report["shadowing"].append(row)
        check(
            "bounded shadowing transpose",
            np.allclose(result["gradient"], result["adjoint_gradient"], atol=1e-12),
            length=length,
        )
        check(
            "segmented bounded shadowing equations",
            result["continuity_residual"] < 1e-12
            and max(item["maximum_difference"] for item in result["segmented"]) < 1e-9,
            length=length,
        )
    check(
        "nonzero response omitted by bounded shadowing",
        abs(result["gradient"][0, 1]) < 0.03 and abs(exact[0, 1] - result["gradient"][0, 1]) > 0.4,
        full=float(exact[0, 1]),
        bounded=float(result["gradient"][0, 1]),
    )
    for harmonic in (2, 4):
        for epsilon in (0.1, 0.03):
            previous = None
            for size in (128, 256, 512):
                references = [expanding_stationary_observations(sign * epsilon, harmonic, size) for sign in (1, -1)]
                reference = (references[0]["observations"] - references[1]["observations"]) / (2 * epsilon)
                check(
                    "nonlinear invariant-density equations",
                    all(
                        max(item[key] for key in ("residual", "mass_error", "inverse_residual")) < 1e-10
                        and item["minimum_density"] > 0
                        for item in references
                    ),
                    h=harmonic,
                    epsilon=epsilon,
                    size=size,
                )
                if previous is not None and np.max(abs(previous - reference)) < 1e-10:
                    break
                previous = reference
            else:
                raise AssertionError("Nonlinear reference resolution is insufficient")
            for budget, (ensembles, particles, burnin, samples, seed) in enumerate(
                (
                    (32, 1024, 32, 32, 123),
                    (64, 2048, 64, 64, 456),
                )
            ):
                identity = f"h{harmonic}_eps{epsilon}_budget{budget}"
                initial = np.random.default_rng(seed).uniform(size=(ensembles, particles))
                means = []
                begin = time.perf_counter()
                for parameter in (epsilon, -epsilon):
                    x = initial.copy()
                    total = np.zeros((ensembles, particles, 3))
                    for step in range(burnin + samples):
                        x = (2 * x + parameter * np.sin(2 * np.pi * harmonic * x) / (2 * np.pi)) % 1
                        if step >= burnin:
                            total += np.cos(2 * np.pi * x[..., None] * report["observables"]) / samples
                    means.append(total.mean(axis=1))
                derivatives = (means[0] - means[1]) / (2 * epsilon)
                mean = derivatives.mean(axis=0)
                error = derivatives.std(axis=0, ddof=1) / np.sqrt(ensembles)
                row = dict(
                    harmonic=harmonic,
                    epsilon=epsilon,
                    seed=seed,
                    ensembles=ensembles,
                    particles=particles,
                    burnin=burnin,
                    samples=samples,
                    mean=mean.tolist(),
                    standard_error=error.tolist(),
                    nonlinear_reference=reference.tolist(),
                    infinitesimal_reference=exact[:, harmonic.bit_length() - 1].tolist(),
                    reference_grid=size,
                    finite_step_bias=(reference - exact[:, harmonic.bit_length() - 1]).tolist(),
                    seconds=time.perf_counter() - begin,
                )
                report["ensembles"].append(row)
                for name, value in (
                    ("initial", initial),
                    ("plus", means[0]),
                    ("minus", means[1]),
                    ("derivatives", derivatives),
                ):
                    arrays[identity + "_" + name] = value
                check(
                    "independent nonlinear forward response",
                    np.all(abs(mean - reference) <= 4 * error + 1e-10),
                    h=harmonic,
                    epsilon=epsilon,
                    budget=budget,
                )
                check(
                    "nonzero forward response resolved",
                    abs(mean[0]) > 4 * error[0],
                    h=harmonic,
                    epsilon=epsilon,
                    budget=budget,
                )
                print(json.dumps(dict(h=harmonic, epsilon=epsilon, budget=budget, seconds=row["seconds"])), flush=True)
    path = directory / "raw-evidence.npz"
    np.savez_compressed(path, **arrays)
    report.update(
        status="passed",
        arrays=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
        decision="The full-density benchmark resolves nonzero responses absent from bounded shadowing. "
        "Dense density grids do not provide a scalable ocean estimator; ocean stationarity "
        "and an appropriate trajectory-based full-response method remain unverified.",
    )
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
