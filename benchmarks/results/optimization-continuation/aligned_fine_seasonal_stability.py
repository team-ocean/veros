"""Bounded native Floquet products at a verified corrected-domain seasonal state."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs

from benchmarks.ad_demos.baseline import configure

configure("cpu")

import jax.numpy as jnp

from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.grid_reference import refined_horizontal_origins
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean, YEAR
from veros.ocean_response import OceanMap

root = Path(__file__).parent
output = root / "aligned-fine-seasonal-stability.json"
assert not output.exists()
started = time.perf_counter()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


parent = root / "aligned-fine-seasonal-root.json"
prior = json.loads(parent.read_text())
assert prior["root_converged"] and prior["independent_state_residual"] < 1e-10
record = prior["state_snapshot"]
snapshot = Path(record["path"])
assert reference(snapshot)["sha256"] == record["sha256"]
with np.load(snapshot) as data:
    state, inputs, expected = data["state"], data["inputs"], data["mapped_state"]
provenance = collect(prior["config"], source_directory=root / (output.stem + "-sources"))
for name, digest in prior["provenance"]["source_sha256"].items():
    if name.startswith("veros/") or name in (
        "benchmarks/ad_demos/research_ocean.py",
        "benchmarks/ad_demos/adjusted_basin.py",
        "benchmarks/ad_demos/grid_reference.py",
    ):
        assert provenance["source_sha256"][name] == digest
products = root / "aligned-fine-seasonal-products"
products.mkdir(exist_ok=True)
report = dict(
    status="running",
    phase="setup",
    config=prior["config"],
    parent=reference(parent),
    state_snapshot=record,
    producer=reference(Path(__file__)),
    provenance=provenance,
    products=[],
    independent_checks=[],
    eigensolver=dict(k=4, which="LM", ncv=12, tolerance=1e-6, max_iterations=4, seed=19),
    scope="Four largest-modulus native annual-map eigenpairs on the corrected fine seasonal state. "
    "Each requested product is retained for source-bound reuse, and returned pairs receive fresh full-state "
    "checks. The state, stability and sensitivity gates remain separate; this is not a complete closure case.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(prior["config"], CASES["closure_seasonal"])
    settings = dict(ocean.sim.state.settings.items())
    settings.update(
        nx=16,
        ny=20,
        nz=8,
        dt_tracer=10800.0,
        dt_mom=150.0,
        **refined_horizontal_origins(ocean.initial.variables, ocean.sim.state.settings, 2),
    )
    fine = type(ocean.sim)(override=settings)
    fine.setup()
    prepared = fine.prepare_integrator(record_diagnostics=(), checkpoint=True)
    adapter = OceanMap(prepared, {}, lambda carry: jnp.zeros(1), period_steps=round(YEAR / settings["dt_tracer"]))
    zero = jnp.zeros_like(inputs)
    mapped = np.asarray(adapter.mapping(state, inputs))
    np.testing.assert_array_equal(mapped, expected)
    report["state_residual"] = float(np.max(abs(mapped - state)))
    assert report["state_residual"] < 1e-10

    def native(vector, *, fresh=False):
        vector = np.asarray(vector, dtype=state.dtype)
        digest = hashlib.sha256(vector.tobytes()).hexdigest()
        target = products / (digest + ".npz")
        if target.exists() and not fresh:
            with np.load(target) as data:
                np.testing.assert_array_equal(vector, data["vector"])
                return data["image"]
        begin = time.perf_counter()
        image = np.asarray(adapter.product(state, inputs, vector, zero))
        assert np.all(np.isfinite(image))
        if not fresh:
            np.savez_compressed(target, vector=vector, image=image)
            report["products"].append(dict(snapshot=reference(target), seconds=time.perf_counter() - begin))
            save()
        return image

    report["phase"] = "largest_modulus_arnoldi"
    save()
    operator = LinearOperator((state.size, state.size), matvec=native, dtype=state.dtype)
    try:
        values, vectors = eigs(
            operator,
            k=4,
            which="LM",
            ncv=12,
            maxiter=4,
            tol=1e-6,
            v0=np.random.default_rng(19).normal(size=state.size),
        )
        report["eigensolver"]["stopping"] = "converged"
    except ArpackNoConvergence as error:
        values, vectors = error.eigenvalues, error.eigenvectors
        report["eigensolver"].update(stopping="iteration_limit", error=str(error))
    target = root / "aligned-fine-seasonal-eigenpairs.npz"
    np.savez_compressed(target, values=values, vectors=vectors)
    report["eigenpair_snapshot"] = reference(target)
    report["eigenvalues"] = np.column_stack((values.real, values.imag)).tolist()
    report["phase"] = "independent_native_checks"
    save()
    for value, vector in zip(values, vectors.T):
        vector = vector / np.max(abs(vector))
        image = native(vector.real, fresh=True)
        if np.any(vector.imag):
            image = image + 1j * native(vector.imag, fresh=True)
        residual = float(np.linalg.norm(image - value * vector) / np.linalg.norm(vector))
        report["independent_checks"].append(dict(value=[float(value.real), float(value.imag)], residual=residual))
        save()
    radius = float(np.max(abs(values))) if values.size else None
    residual = max((entry["residual"] for entry in report["independent_checks"]), default=float("inf"))
    passed = values.size >= 4 and radius < 1 and residual < min(1e-5, 1 - radius)
    report.update(
        status="passed" if passed else "unresolved",
        phase="complete",
        spectral_radius=radius,
        stability_residual=residual,
        stability_verified=bool(passed),
        implicit_sensitivity_verified=False,
        closure_case_completed=False,
    )
except Exception as error:
    import traceback

    report.update(
        status="error",
        error=dict(type=type(error).__name__, message=str(error)),
        traceback=traceback.format_exc(),
    )
    save()
    raise
save()
print({key: report.get(key) for key in ("status", "seconds", "spectral_radius", "stability_residual")})
