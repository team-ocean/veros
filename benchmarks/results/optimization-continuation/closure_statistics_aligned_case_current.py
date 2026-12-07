"""Run the complete statistical closure case with its checked aligned fine target."""

from pathlib import Path
import copy
import hashlib
import json
import sys
import time
import traceback
import zipfile

import numpy as np
from scipy.special import expit

root = Path(__file__).resolve().parent
parent = root / "closure-statistics-aligned-reference-baseline-current/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "passed" and prior["reference_completed"]
directory = root / "closure-statistics-aligned-case-current"
assert not directory.exists()
directory.mkdir()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(record):
    path = Path(record["path"])
    assert reference(path)["sha256"] == record["sha256"]
    return path


physics = directory / "physics"
with zipfile.ZipFile(prior["provenance"]["source_snapshot"]) as archive:
    for name, digest in prior["provenance"]["source_sha256"].items():
        contents = archive.read(name)
        assert hashlib.sha256(contents).hexdigest() == digest, name
        if name.startswith("veros/"):
            target = physics / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(contents)
for name, digest in prior["provenance"]["native_extensions"].items():
    contents = Path(name).read_bytes()
    assert hashlib.sha256(contents).hexdigest() == digest
    (physics / name).write_bytes(contents)
sys.path.insert(0, str(physics))
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax.numpy as jnp
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos import research, tracer_reference
from veros.adjustment import ImplicitResponse

started = time.perf_counter()
config = dict(prior["config"], artifact_directory=str(directory))
output = directory / "result.json"
metadata = prior["metrics"]["refined_reference"]
dataset_path = checked(dict(path=metadata["dataset"], sha256=metadata["sha256"]))
with np.load(dataset_path) as data:
    saved_data = {name: data[name] for name in data.files}
with np.load(checked(prior["target_snapshot"])) as data:
    saved_target, thresholds = data["target"], data["thresholds"]
audit = metadata["adjusted_responses"][0]
assert audit["response"] == "statistics" and audit["heldout"]
assert audit["residual"] < 1e-7 and audit["spectral_radius"] < 1
assert audit["stability_residual"] < min(1e-5, 1 - audit["spectral_radius"])
assert audit["sensitivity_residual"] < 1e-5
assert audit["independent_statistics_passed"] and audit["starting_state_passed"]
assert audit["starting_state_error"] <= 1e-4 and audit["independent_seeds"] == [47, 48, 49, 50]
assert len(prior["fine_state_relaxations"]) == 2
for item in prior["fine_state_relaxations"]:
    with np.load(checked(item["snapshot"])) as data:
        residual = float(np.max(abs(data["mapped_state"] - data["state"])))
        assert residual == item["residual"] and residual < item["original_gate"]
        if item is prior["fine_state_relaxations"][0]:
            samples = data["observations"]
            mean = np.mean(samples, axis=0)
            reconstructed = np.stack(
                (mean, np.mean((samples - mean) ** 2, axis=0), np.mean(expit(samples - thresholds), axis=0))
            )
            np.testing.assert_allclose(reconstructed, saved_target, rtol=1e-12, atol=1e-12)
ensembles = np.asarray(audit["independent_forward_statistics"])
assert ensembles.shape == (4,) + saved_target.shape
standard_error = np.std(ensembles, axis=0, ddof=1) / 2
np.testing.assert_allclose(standard_error, audit["standard_error"], rtol=1e-12, atol=1e-15)
assert np.all(abs(np.mean(ensembles, axis=0) - saved_target) <= 3 * standard_error + 1e-4)
assert all(item["status"] == "verified" for item in prior["provider_audits"])
assert all(item["relative_error"] < 1e-8 for provider in prior["provider_audits"] for item in provider["holdouts"])
report = dict(
    status="running",
    demo="closure_statistics",
    config=config,
    producer=reference(Path(__file__)),
    parent=reference(parent),
    provenance=collect(config, source_directory=directory / "sources"),
    root_snapshots={},
    forward_evaluations=[],
    fine_reference_reuses=[],
    completed_case=False,
    scope="Complete original statistical closure program on the declared stable basin, with fresh coarse "
    "validation, tendency fit, fitted-branch checks, circulation transfer and statistical derivative ensembles. "
    "Reuse the separately validated aligned fine target only after exact dataset, native settings, "
    "threshold, sampling-budget and source checks. No scientific criterion or numerical gate changes.",
)
for name, digest in prior["provenance"]["source_sha256"].items():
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
        assert report["provenance"]["source_sha256"][name] == digest, name
checks = Checks()
report.update(checks=checks.items, metrics=checks.metrics)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


checks.on_update = save
original_build = tracer_reference.build


def build(ocean, carry, **kwargs):
    assert kwargs == dict(n_states=8, seed=31, refinement=2, projection="conservative", withheld_seed=47)
    result = original_build(ocean, carry, **kwargs)
    current = result["metadata"]
    with np.load(current["dataset"]) as data:
        assert set(data.files) == set(saved_data)
        assert all(np.array_equal(data[name], saved_data[name]) for name in data.files)
    assert current["native_fine_settings"] == metadata["native_fine_settings"]
    current["adjusted_responses"].extend(copy.deepcopy(metadata["adjusted_responses"]))

    def target(kind, *, steps, heldout, statistics=None):
        assert kind == "statistics" and heldout and statistics is not None
        assert steps == round(360 * 86400 / ocean.dt)
        assert np.array_equal(np.asarray(statistics["thresholds"]), thresholds)
        assert statistics["sample_stride"] * 2 == audit["sample_stride"]
        assert statistics["window_steps"] * 2 == audit["window_steps"]
        assert statistics["burnin_steps"] * 2 == audit["burnin_steps"]
        assert statistics["n_windows"] == audit["n_windows"] == 32
        report["fine_reference_reuses"].append(
            dict(
                parent=reference(parent),
                target=prior["target_snapshot"],
                dataset=reference(Path(current["dataset"])),
                exact_dataset_arrays=True,
                same_native_settings=True,
                thresholds=thresholds.tolist(),
                sampling=dict(audit, independent_forward_statistics=None, standard_error=None),
            )
        )
        save()
        return jnp.asarray(saved_target)

    result["response_target"] = target
    return result


tracer_reference.build = build
original_solve = ImplicitResponse.solve
engines = []


def persist(engine, result):
    key = hashlib.sha256(result["inputs"].tobytes()).hexdigest()
    snapshot = directory / ("coarse-root-" + key + ".npz")
    if not snapshot.exists():
        np.savez_compressed(
            snapshot, **{name: result[name] for name in ("state", "inputs", "initial_state", "observations")}
        )
    report["root_snapshots"][key] = dict(
        snapshot=reference(snapshot),
        metadata={
            name: value
            for name, value in result.items()
            if name not in ("state", "inputs", "initial_state", "observations")
        },
    )


def solve(self, inputs):
    if self not in engines:
        engines.append(self)
    result = original_solve(self, inputs)
    if result["converged"]:
        persist(self, result)
    save()
    return result


ImplicitResponse.solve = solve
original_forward = Response.forward_statistics


def forward(self, z, *, seed=0, doubled=False, realized=False):
    event = dict(
        controls=np.asarray(z).tolist(),
        full_controls=np.asarray(self.full(z)).tolist(),
        seed=seed,
        doubled=doubled,
        realized=realized,
        thresholds=np.asarray(self.thresholds).tolist(),
        window_steps=self.window_steps,
        burnin_steps=self.burnin_steps,
        n_windows=self.windows * (2 if doubled else 1),
        status="running",
    )
    report["forward_evaluations"].append(event)
    save()
    values = np.asarray(original_forward(self, z, seed=seed, doubled=doubled, realized=realized))
    event.update(status="complete", statistics=values.tolist())
    save()
    return jnp.asarray(values)


Response.forward_statistics = forward
save()
try:
    research.run("closure_statistics", config, checks)
    assert len(checks.items) == 41 and len(report["fine_reference_reuses"]) == 1
    report.update(status="passed" if all(item["passed"] for item in checks.items) else "failed", completed_case=True)
except Exception as error:
    report.update(status="error", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
for engine in engines:
    for result in engine.cache.values():
        if result["converged"]:
            persist(engine, result)
save()
print(dict(status=report["status"], checks=len(checks.items), seconds=report["seconds"], error=report.get("error")))
