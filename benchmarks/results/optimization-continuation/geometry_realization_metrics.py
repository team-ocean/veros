"""Check rounded-layer classification on the fitted nonuniform global grid."""

from pathlib import Path
import hashlib
import json

import numpy as np

from benchmarks.ad_demos.baseline import configure

configure("cpu")

import jax.numpy as jnp

from benchmarks.ad_demos.__main__ import write_result
from veros.core.numerics import u_centered_grid

root = Path(__file__).parent
output = root / "geometry-realization-metrics.json"
assert not output.exists()
parent = root / "geometry-local-deferred/result.json"
report = json.loads(parent.read_text())
fit = report["metrics"]["fitted"]
base = jnp.asarray(
    [50.0, 70.0, 100.0, 140.0, 190.0, 240.0, 290.0, 340.0, 390.0, 440.0, 490.0, 540.0, 590.0, 640.0, 690.0]
)[::-1]
widths = base * jnp.exp(0.15 * fit[2] * jnp.linspace(-1, 1, base.size))
widths *= jnp.sum(base) / jnp.sum(widths)
_, _, zw = u_centered_grid(widths, jnp.zeros_like(widths), jnp.zeros_like(widths), jnp.zeros_like(widths))
zw -= zw[-1]
interfaces = jnp.concatenate((jnp.zeros(1), jnp.cumsum(widths[::-1])))
requested = 100 * jnp.exp(0.5 * fit[3])
selected = int(jnp.argmin(abs(interfaces - requested)))
depth = interfaces[selected]
count = int(jnp.sum(depth > -zw))
bottom = int(jnp.clip(widths.size - count, 0, widths.size - 1))
fraction = float((depth + zw[bottom]) / widths[bottom])
result = dict(
    status="measured",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent.resolve()), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    controls=fit,
    widths=np.asarray(widths).tolist(),
    native_zw=np.asarray(zw).tolist(),
    requested_depth=float(requested),
    rounded_depth=float(depth),
    selected_whole_layers=selected,
    legacy_count=count,
    legacy_fraction=fraction,
    legacy_admissible=bool(depth == 0 or fraction >= 0.1),
    new_ocean_timestep_calls=0,
    scope="Native metric/control reproduction only. Rounded whole-cell interfaces "
    "must retain their selected integer layer count; a recomputed floating comparison may disagree. "
    "A full carried-state regression is required before changing realization behavior.",
)
write_result(output, result)
print(
    {
        key: result[key]
        for key in (
            "requested_depth",
            "rounded_depth",
            "selected_whole_layers",
            "legacy_count",
            "legacy_fraction",
            "legacy_admissible",
        )
    }
)
