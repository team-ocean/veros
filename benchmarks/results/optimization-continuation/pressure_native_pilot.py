"""Paired native seven-day derivatives with iterative and direct pressure."""

from pathlib import Path
import hashlib
import time
import sys

from benchmarks.ad_demos.baseline import configure
configure("cpu")

import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

sys.path.insert(0, str(Path(__file__).parent))
from direct_pressure import install

root = Path(__file__).parent / "pressure-native"
root.mkdir(exist_ok=True)
path = root / "result.json"
assert not path.exists()
config = dict(setup="global_4deg", physics="default", mode="study", steps=7,
              spinup_steps=0, neutral_policy="nonstable", ram_checkpoints=16,
              disk_checkpoints=0, device="cpu")
started = time.perf_counter()
snapshot = Path("benchmarks/results/optimization-m1/derivative-path/native-prepared-initial.npz")
report = dict(status="running", config=config, provenance=collect(config, source_directory=root / "sources"),
              probe_source_snapshot=__file__, probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              intervention_source=dict(path=str(Path(install.__code__.co_filename)),
                                       sha256=hashlib.sha256(Path(install.__code__.co_filename).read_bytes()).hexdigest()),
              snapshot=dict(path=str(snapshot), sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()),
              scope="Native seven-day paired pressure intervention from the same saved 360-day prepared carry. No ten-year acceptance.",
              variants=[])

def save():
    report["seconds"] = time.perf_counter() - started
    write_result(path, report)

save()
for variant in ("iterative", "direct"):
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    with np.load(snapshot) as data:
        fields = set(data.files) - {"failure_code", "failed_iteration"}
        assert fields == set(ocean.initial.variables.fields())
        ocean.initial = ocean.prepared.replace_variables(ocean.initial, **{n: jnp.asarray(data[n]) for n in fields})
        ocean.initial = ocean.initial._replace(failure_code=jnp.asarray(data["failure_code"]),
                                              failed_iteration=jnp.asarray(data["failed_iteration"]))
    row = dict(variant=variant, measurements=[])
    if variant == "direct":
        row["factor"] = install(ocean.prepared)
    report["variants"].append(row)
    response = Response(ocean, (2, 3, 6, 7), config)
    provider = response.finite_provider()
    provider.activate("tangent")
    point = jnp.zeros(4)
    direction = jnp.arange(1, 5, dtype=point.dtype)
    direction /= jnp.linalg.norm(direction)
    base, parameters = provider.controls(point, 0, 0)
    _, (dc, dp) = jax.jvp(lambda z: provider.controls(z, 0, 0), (point,), (direction,))
    pairs = [(eps, *provider.controls(point + eps * direction, 0, 0),
              *provider.controls(point - eps * direction, 0, 0)) for eps in (1e-4, 1e-5, 1e-6)]
    begin = time.perf_counter()
    for step in range(1, 8):
        if step == 1:
            def observed(z):
                c, p = provider.controls(z, 0, 0)
                end, _ = ocean.prepared.step(c, parameters=p)
                return ocean.observe(end)[jnp.array([ocean.heat_index, ocean.amoc_index])]
            weights = jnp.array([.3, -.7])
            _, product = jax.jvp(observed, (point,), (direction,))
            _, pullback = jax.vjp(observed, point)
            lhs, rhs = float(weights @ product), float(pullback(weights)[0] @ direction)
            row["one_step_transpose"] = dict(jvp_dot=lhs, vjp_dot=rhs, relative_error=abs(lhs-rhs)/max(abs(lhs), abs(rhs), 1e-30))
        _, dc = provider.tangent_step(base, parameters, dc, dp)
        base, _ = ocean.prepared.step(base, parameters=parameters)
        updated = []
        for eps, plus, pp, minus, pm in pairs:
            plus, _ = ocean.prepared.step(plus, parameters=pp)
            minus, _ = ocean.prepared.step(minus, parameters=pm)
            updated.append((eps, plus, pp, minus, pm))
        pairs = updated
        if step not in (1, 3, 7):
            continue
        value, product = jax.jvp(ocean.observe, (base,), (dc,))
        indices = jnp.array([ocean.heat_index, ocean.amoc_index])
        sample = dict(step=step, values=np.asarray(value[indices]).tolist(),
                      products=np.asarray(product[indices]).tolist(), finite_differences=[])
        for eps, plus, pp, minus, pm in pairs:
            for carry in (base, plus, minus):
                ocean.prepared.check_status(carry)
            fd = (ocean.observe(plus) - ocean.observe(minus)) / (2 * eps)
            sample["finite_differences"].append(dict(epsilon=eps, heat=float(fd[ocean.heat_index]), amoc=float(fd[ocean.amoc_index])))
        row["measurements"].append(sample)
        save()
    row["seconds"] = time.perf_counter() - begin
    save()
report["status"] = "measured"
save()
