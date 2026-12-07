"""Estimate Ritz residuals from retained native annual-map products."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).parent
output = root / "aligned-fine-seasonal-ritz-completion.json"
assert not output.exists()
started = time.perf_counter()
source = root / "aligned-fine-seasonal-stability.json"
guard = json.loads((root / "aligned-fine-seasonal-stability-guard.json").read_text())
report = json.loads(source.read_text())
assert guard.get("status") == "resource_stop" or report.get("phase") == "complete"
prefix = root / "aligned-fine-seasonal-stability-terminal-prefix.json"
assert not prefix.exists()
write_result(prefix, report)


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


vectors, images = [], []
for item in report["products"]:
    record = item["snapshot"]
    path = Path(record["path"])
    assert reference(path)["sha256"] == record["sha256"]
    with np.load(path) as data:
        vectors.append(data["vector"])
        images.append(data["image"])
v, a = np.column_stack(vectors), np.column_stack(images)
q, singular, vt = np.linalg.svd(v, full_matrices=False)
keep = singular > singular[0] * 1e-10
q = q[:, keep]
coefficients = vt[keep].T / singular[keep]
aq = a @ coefficients
h = q.T @ aq
values, small = np.linalg.eig(h)
selected = np.argsort(abs(values))[::-1][:4]
values, small = values[selected], small[:, selected]
full, products = q @ small, aq @ small
residuals = np.linalg.norm(products - full * values, axis=0) / np.linalg.norm(full, axis=0)
target = root / "aligned-fine-seasonal-ritz-completion-pairs.npz"
np.savez_compressed(target, values=values, vectors=full, images=products)
result = dict(
    status="measured",
    producer=reference(Path(__file__)),
    parent=reference(prefix),
    state_snapshot=report["state_snapshot"],
    product_count=len(vectors),
    retained_rank=int(sum(keep)),
    singular_values=singular.tolist(),
    eigenvalues=np.column_stack((values.real, values.imag)).tolist(),
    represented_residuals=residuals.tolist(),
    original_residual_gate=1e-5,
    all_represented_residuals_pass=bool(np.all(residuals < 1e-5)),
    eigenpair_snapshot=reference(target),
    new_ocean_operator_calls=0,
    fresh_native_eigenpair_checks_passed=False,
    stability_verified=False,
    scope="Rayleigh-Ritz estimates on the union of saved native Krylov vectors. Retained product combinations "
    "supply residual estimates; fresh full native eigenpair checks and dominant-spectrum assessment are "
    "still required. This audit does not certify annual stability or complete a closure case.",
    seconds=time.perf_counter() - started,
)
write_result(output, result)
print({key: result[key] for key in ("product_count", "retained_rank", "represented_residuals", "eigenvalues")})
