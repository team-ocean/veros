"""Bounded native Floquet products at a verified corrected-domain seasonal state."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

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
output = root / "aligned-fine-seasonal-recycled-refined-stability.json"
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
products = root / "aligned-fine-seasonal-recycled-refined-products"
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
    eigensolver=dict(
        k=4,
        selection="largest modulus",
        method="augmented retained Krylov Rayleigh-Ritz",
        maximum_new_products=12,
        original_residual_gate=1e-5,
    ),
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

    prefix = root / "aligned-fine-seasonal-stability-terminal-prefix.json"
    previous = json.loads(prefix.read_text())
    continuation = root / "aligned-fine-seasonal-recycled-stability.json"
    prior_basis = json.loads(continuation.read_text())
    assert prior_basis["status"] == "unresolved" and prior_basis["phase"] == "complete"
    assert prior_basis["state_snapshot"] == previous["state_snapshot"]
    report["continuation_parent"] = reference(continuation)
    previous = dict(previous, products=previous["products"] + prior_basis["products"])
    report["recycled_parent"] = reference(prefix)
    assert previous["state_snapshot"] == record
    columns, images = [], []
    for item in previous["products"]:
        entry = item["snapshot"]
        path = Path(entry["path"])
        assert reference(path)["sha256"] == entry["sha256"]
        with np.load(path) as data:
            columns.append(data["vector"])
            images.append(data["image"])
    v, a = np.column_stack(columns), np.column_stack(images)
    q, singular, vt = np.linalg.svd(v, full_matrices=False)
    keep = singular > singular[0] * 1e-10
    q = q[:, keep]
    aq = a @ (vt[keep].T / singular[keep])
    report["reused_native_products"] = len(columns)
    report["ritz_history"] = []

    def ritz(stage):
        h = q.T @ aq
        values, small = np.linalg.eig(h)
        selected = np.argsort(abs(values))[::-1][:4]
        values, small = values[selected], small[:, selected]
        vectors, products = q @ small, aq @ small
        residuals = np.linalg.norm(products - vectors * values, axis=0) / np.linalg.norm(vectors, axis=0)
        report["ritz_history"].append(
            dict(
                stage=stage,
                rank=q.shape[1],
                represented_residuals=residuals.tolist(),
                eigenvalues=np.column_stack((values.real, values.imag)).tolist(),
            )
        )
        save()
        return values, vectors, products, residuals

    new_count = 0

    def add(vector, label):
        global q, aq, new_count
        vector = np.asarray(vector, dtype=state.dtype)
        original_norm = np.linalg.norm(vector)
        vector = vector - q @ (q.T @ vector)
        vector = vector - q @ (q.T @ vector)
        norm = np.linalg.norm(vector)
        if norm <= 1e-8 * original_norm:
            return False
        vector = vector / norm
        image = native(vector)
        q, aq = np.column_stack((q, vector)), np.column_stack((aq, image))
        new_count += 1
        report["new_basis_products"] = new_count
        report.setdefault("basis_labels", []).append(label)
        return True

    values, vectors, projected, residuals = ritz("retained_prefix")
    seed_parent = root / "fine-sparse-current-verification/products.json"
    seeds = json.loads(seed_parent.read_text())
    seed_record = seeds["snapshot"]
    seed_path = Path(seed_record["path"])
    assert reference(seed_path)["sha256"] == seed_record["sha256"]
    report["candidate_mode_parent"] = reference(seed_parent)
    report["phase"] = "recycled_mode_products"
    save()
    with np.load(seed_path) as data:
        old_values, old_vectors = data["values"], data["full_vectors"]
    for index, (old_value, old_vector) in enumerate(zip(old_values, old_vectors)):
        if old_value.imag < -1e-15:
            continue
        for component, vector in (("real", old_vector.real), ("imag", old_vector.imag)):
            if np.linalg.norm(vector) <= 1e-12:
                continue
            if add(vector, dict(old_mode=index, component=component)):
                values, vectors, projected, residuals = ritz("recycled_mode")
            if np.max(residuals) < 1e-5:
                break
        if np.max(residuals) < 1e-5:
            break
    while np.max(residuals) >= 1e-5 and new_count < 12:
        report["phase"] = "ritz_residual_expansion"
        save()
        errors = projected - vectors * values
        index = int(np.argmax(residuals))
        components = (errors[:, index].real, errors[:, index].imag)
        vector = max(components, key=np.linalg.norm)
        if not add(vector, dict(ritz_pair=index, method="largest unresolved Ritz residual")):
            break
        values, vectors, projected, residuals = ritz("residual_expansion")
    target = root / "aligned-fine-seasonal-recycled-refined-eigenpairs.npz"
    np.savez_compressed(target, values=values, vectors=vectors, images=projected)
    report["eigenpair_snapshot"] = reference(target)
    report["eigenvalues"] = np.column_stack((values.real, values.imag)).tolist()
    report["represented_residuals"] = residuals.tolist()
    report["phase"] = "independent_native_checks"
    save()
    if np.max(residuals) < 1e-5:
        for value, vector in zip(values, vectors.T):
            vector = vector / np.max(abs(vector))
            image = native(vector.real, fresh=True)
            if np.any(vector.imag):
                image = image + 1j * native(vector.imag, fresh=True)
            residual = float(np.linalg.norm(image - value * vector) / np.linalg.norm(vector))
            report["independent_checks"].append(dict(value=[float(value.real), float(value.imag)], residual=residual))
            save()
    radius = float(np.max(abs(values)))
    error = max((entry["residual"] for entry in report["independent_checks"]), default=float("inf"))
    passed = len(report["independent_checks"]) == 4 and radius < 1 and error < min(1e-5, 1 - radius)
    report.update(
        status="passed" if passed else "unresolved",
        phase="complete",
        spectral_radius=radius,
        stability_residual=error,
        stability_verified=bool(passed),
        implicit_sensitivity_verified=False,
        closure_case_completed=False,
        scope="Largest-modulus Rayleigh-Ritz search on the retained random Krylov space, augmented by old "
        "leading modes only after fresh corrected annual-map products. No old eigenvalue is transferred. "
        "New residual directions expand unresolved pairs, and all four returned pairs require independent "
        "full native residual checks at the original 1e-5 gate. No complete closure case is accepted.",
    )
except Exception as error:
    import traceback

    report.update(
        status="error", error=dict(type=type(error).__name__, message=str(error)), traceback=traceback.format_exc()
    )
    save()
    raise
save()
print({key: report.get(key) for key in ("status", "seconds", "spectral_radius", "stability_residual")})
