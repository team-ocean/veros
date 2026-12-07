"""Check differentiated native mixing matrix construction against dense transposes."""

from pathlib import Path
import hashlib
import json
import os
import time

root = Path(__file__).resolve().parent


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def verify(item):
    assert ref(item["path"])["sha256"] == item["sha256"]


local_path = root / "geometry-inverse-transpose-localization-gpu/result.json"
local = json.loads(local_path.read_text())
forward_path = root / "geometry-native-step-backend-opt0-jvp-gpu/result.json"
forward = json.loads(forward_path.read_text())
partition_path = root / "geometry-native-seed-partition-gpu/result.json"
partition = json.loads(partition_path.read_text())
history_path = root / "geometry-numpy-history-metadata-isolated-v2-probe/result.json"
history = json.loads(history_path.read_text())
for report in (local, forward, partition, history):
    assert report["status"] == "measured"
    verify(report["producer"])
for name in ("veros/core/special/tdma_.py", "veros/core/thermodynamics.py", "veros/core/isoneutral/diffusion.py"):
    assert ref(name)["sha256"] == local["provenance"]["source_sha256"][name]
os.environ["XLA_FLAGS"] = local["config"]["xla_flags"]
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")
from benchmarks.ad_demos.baseline import configure
configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from veros.core.special.tdma_ import tdma

assert jax.default_backend() == "gpu"
directory = root / "geometry-native-mixing-construction-reduction-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
seed = next(row["arrays"] for row in local["windows"] if row["start"] == 0)
frame = next(row["arrays"] for row in local["tangents"] if row["boundary"] == 0)
for item in (seed, frame, forward["ordinary"], history["snapshots"]):
    verify(item)
with np.load(frame["path"]) as arrays:
    mask = arrays["value_hfacT"][2:-2, 2:-2] > 0
    width = arrays["value_dzt"] * np.where(mask, arrays["value_hfacT"][2:-2, 2:-2], 1)
    dzw = arrays["value_dzw"]
with np.load(history["snapshots"]["path"]) as arrays:
    assert np.array_equal(mask, arrays["maskT"][2:-2, 2:-2])
    bottom = arrays["kbot"][2:-2, 2:-2] - 1
    taup1 = int(arrays["taup1"])
edge = mask & (np.arange(mask.shape[-1]) == bottom[..., None])


def diagonals(kappa):
    delta = np.zeros_like(width)
    delta[..., :-1] = 86400 / dzw[:-1] * kappa[2:-2, 2:-2, :-1]
    lower = np.zeros_like(width)
    lower[..., 1:] = -delta[..., :-1] / width[..., 1:]
    upper = -delta / width
    diagonal = 1 + delta / width
    diagonal[..., 1:] += delta[..., :-1] / width[..., 1:]
    diagonal = np.where(edge, 1 + delta / width, diagonal)
    return (np.where(mask & ~edge, lower, 0), np.where(mask, diagonal, 1), np.where(mask, upper, 0))


with np.load(forward["ordinary"]["path"]) as arrays:
    coefficients = diagonals(arrays["K_33"]) + diagonals(arrays["kappaH"])
    diffusivities = (arrays["K_33"][2:-2, 2:-2], arrays["kappaH"][2:-2, 2:-2])
with np.load(seed["path"]) as arrays:
    seeds = [arrays["terminal_" + field][2:-2, 2:-2, :, taup1] for field in ("temp", "salt")]


def mix(*args):
    redi, vertical, thickness, spacing, temperature, salinity = args
    water, edges = jnp.asarray(mask), jnp.asarray(edge)
    def matrix(diffusivity):
        delta = jnp.zeros_like(thickness).at[..., :-1].set(86400 / spacing[:-1] * diffusivity[..., :-1])
        a = jnp.zeros_like(thickness).at[..., 1:].set(-delta[..., :-1] / thickness[..., 1:])
        b = jnp.zeros_like(thickness).at[..., 1:].set(1 + (delta[..., 1:] + delta[..., :-1]) / thickness[..., 1:])
        b = jnp.where(edges, 1 + delta / thickness, b)
        c = jnp.zeros_like(thickness).at[..., :-1].set(-delta[..., :-1] / thickness[..., :-1])
        return a, b, c
    a, b, c = matrix(redi)
    av, bv, cv = matrix(vertical)
    return tuple(tdma(av, bv, cv, tdma(a, b, c, tracer, water, edges), water, edges)
                 for tracer in (temperature, salinity))


def reverse(*args):
    _, pullback = jax.vjp(mix, *args[:-2])
    return pullback(tuple(args[-2:]))


arguments = tuple(jnp.asarray(value) for value in (*diffusivities, width, dzw)) + (jnp.ones(width.shape), jnp.ones(width.shape))
executable = jax.jit(reverse).lower(*arguments, *map(jnp.asarray, seeds)).compile()
gradient = executable(*arguments, *map(jnp.asarray, seeds))
jax.block_until_ready(gradient)
rows = []
tracer_partition = next(row for row in partition["trials"] if row["group"] == "tracers")
verify(tracer_partition["gradient"])
with np.load(tracer_partition["gradient"]["path"]) as native:
    for field, index, seed_index in (("dtemp", (87, 29, 5, 0), 0), ("dsalt", (82, 33, 12, 0), 1)):
        x, y, z, _ = index
        column = (x - 2, y - 2)
        matrices = []
        for offset in (0, 3):
            a, b, c = [value[column] for value in coefficients[offset:offset + 3]]
            matrices.append(np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1))
        analytic = -51840 * np.linalg.solve(matrices[0].T, np.linalg.solve(matrices[1].T, seeds[seed_index][column]))[z]
        actual = -51840 * float(np.asarray(gradient[4 + seed_index])[column + (z,)])
        fds = [sample["finite_difference"] for sample in tracer_partition["histories"] if sample["field"] == field]
        rows.append(dict(field=field, index=list(index), dense_transpose=float(analytic), reduced_native_adjoint=actual,
                         full_native_adjoint=float(native[field][index]), independent_differences=fds,
                         reduced_matches_dense=bool(np.isclose(actual, analytic, rtol=1e-5, atol=1e-9)),
                         dense_matches_differences=all(np.isclose(analytic, value, rtol=1e-5, atol=1e-9) for value in fds)))
np.savez_compressed(directory / "mixing-inputs.npz", **{f"coefficient_{i}": value for i, value in enumerate(coefficients)},
                    mask=mask, edge=edge, temperature_seed=seeds[0], salinity_seed=seeds[1])
report = dict(status="measured", producer=ref(__file__), parents=[ref(path) for path in (local_path, forward_path, partition_path, history_path)],
              input_arrays=ref(directory / "mixing-inputs.npz"), xla_flags=os.environ["XLA_FLAGS"], samples=rows,
              all_reduced_transposes_match=all(row["reduced_matches_dense"] for row in rows),
              all_dense_transposes_match_fd=all(row["dense_matches_differences"] for row in rows),
              new_ocean_steps=0, completed_case=False, seconds=time.perf_counter() - started,
              scope="Native Redi and vertical diffusivities with differentiated diagonal construction, occupied thickness and spacing, full native column shape and both tracer solves. Independent dense transposes reconstruct the two failed history samples. This tests the reduced composition and does not certify the full ocean reverse.")
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(rows))
