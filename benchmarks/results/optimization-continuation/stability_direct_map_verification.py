"""Verify small native multipliers against the preserved cancellation arithmetic."""

from pathlib import Path
import ast
import hashlib
import json
import time
import types
import zipfile

import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from veros.adjustment import ImplicitResponse

root = Path(__file__).resolve().parent
output = root / "stability-direct-map-verification.json"
assert not output.exists()
parent_path = root / "adjusted-geometry-annual-preflight.json"
parent = json.loads(parent_path.read_text())
assert parent["status"] == "failed"
started = time.perf_counter()
source = Path("veros/adjustment.py")
with zipfile.ZipFile(parent["provenance"]["source_snapshot"]) as archive:
    contents = archive.read(str(source))
    assert hashlib.sha256(contents).hexdigest() == parent["provenance"]["source_sha256"][str(source)]
old = types.ModuleType("preserved_adjustment")
exec(compile(contents, "preserved_adjustment.py", "exec"), old.__dict__)
modules = [ast.parse(contents), ast.parse(source.read_text())]
for module in modules:
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "ImplicitResponse")
    cls.body = [node for node in cls.body if not isinstance(node, ast.FunctionDef) or node.name != "stability"]
assert ast.dump(modules[0], include_attributes=False) == ast.dump(modules[1], include_attributes=False)


def engine(cls, matrix):
    n = matrix.shape[0]
    return cls(
        lambda u: np.zeros(n), lambda x, u: matrix @ x + u,
        lambda x, u, dx, du: matrix @ dx + du,
        lambda x, u, seed: (matrix.T @ seed, seed),
        lambda x, u: x, lambda x, u, dx, du: dx,
        lambda x, u, seed: (seed, np.zeros_like(u)),
    )


measurements = []
for n in (2, 4):
    for complex_pairs in (False, True):
        matrix = (
            np.kron(np.diag(np.linspace(1, 0.5, n // 2)), [[0.1, -0.9], [0.9, 0.1]])
            if complex_pairs else np.diag(np.linspace(0.5, 0.9, n))
        ) * 1e-30
        expected = float(np.max(abs(np.linalg.eigvals(matrix))))
        row = dict(size=n, complex_pairs=complex_pairs, expected=expected)
        try:
            radius, residual = engine(old.ImplicitResponse, matrix).stability(np.zeros(n), np.zeros(n))
            row["preserved"] = dict(radius=radius, residual=residual)
            assert not np.isclose(radius, expected, rtol=1e-12, atol=0)
        except Exception as error:
            if isinstance(error, AssertionError):
                raise
            row["preserved"] = dict(error=f"{type(error).__name__}: {error}")
        radius, residual = engine(ImplicitResponse, matrix).stability(np.zeros(n), np.zeros(n))
        assert np.isclose(radius, expected, rtol=1e-12, atol=0) and residual < 1e-40
        row["current"] = dict(radius=radius, residual=residual)
        measurements.append(row)
write_result(output, dict(
    status="passed",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    current_source=dict(path=str(source.resolve()), sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
    only_stability_changed=True,
    measurements=measurements,
    new_ocean_steps=0,
    seconds=time.perf_counter() - started,
))
