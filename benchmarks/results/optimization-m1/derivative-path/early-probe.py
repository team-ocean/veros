from pathlib import Path
import sys, time, hashlib
from benchmarks.ad_demos.baseline import configure

configure()
import jax, jax.numpy as jnp, numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

config = dict(
    setup="global_4deg",
    physics="default",
    mode="acceptance",
    steps=7,
    spinup_steps=360,
    neutral_policy="nonstable",
    ram_checkpoints=16,
    disk_checkpoints=0,
)
root = Path("benchmarks/results/optimization-m1/derivative-path")
path = root / "early-products.json"
started = time.perf_counter()
report = dict(
    status="running",
    config=config,
    provenance=collect(config, source_directory=root / "sources"),
    probe_source_snapshot=str(root / "early-probe.py"),
    probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    samples=[],
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(path, report)


save()
ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
response = Response(ocean, (2, 3, 6, 7), config)
provider = response.finite_provider()
provider.activate("tangent")
point = jnp.zeros(4)
direction = jnp.arange(1, 5, dtype=point.dtype)
direction /= jnp.linalg.norm(direction)
(base, p), (dc, dp) = jax.jvp(lambda z: provider.controls(z, 0, 0), (point,), (direction,))
base, p = provider.controls(point, 0, 0)
for step in range(7):
    _, dc = provider.tangent_step(base, p, dc, dp)
    base, _ = ocean.prepared.step(base, parameters=p)
    ocean.prepared.check_status(base)
names = [
    name
    for name in (
        "temp",
        "salt",
        "u",
        "v",
        "tke",
        "eke",
        "sqrttke",
        "mxl",
        "kappaH",
        "kappaM",
        "Nsqr",
        "rho",
        "Hd",
        "dHd",
        "P_diss_iso",
        "P_diss_skew",
        "P_diss_v",
        "P_diss_nonlin",
        "P_diss_adv",
        "K_diss_v",
        "K_diss_gm",
        "K_diss_h",
        "K_11",
        "K_22",
        "Ai_ez",
        "Ai_nz",
        "Ai_bx",
        "Ai_by",
    )
    if name in base.variables
]


def field(c, name):
    a = np.asarray(getattr(c.variables, name))[2:-2, 2:-2]
    if "timesteps" in c.variables.__metadata__[name].dims:
        a = np.take(a, int(base.variables.tau), axis=c.variables.__metadata__[name].dims.index("timesteps"))
    return a


baseline = {name: field(base, name) for name in names}
products = {name: field(dc, name) for name in names}
wet = np.asarray(base.variables.maskT)[2:-2, 2:-2]
cell = (60, 11, 13)
report["cell"] = cell
report["baseline"] = {name: array[cell].tolist() for name, array in baseline.items()}
report["jvp"] = {name: array[cell].tolist() for name, array in products.items()}
save()
for epsilon in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 1e-7):
    trajectories = []
    for sign in (1, -1):
        current, parameters = provider.controls(point + sign * epsilon * direction, 0, 0)
        for step in range(7):
            current, _ = ocean.prepared.step(current, parameters=parameters)
        ocean.prepared.check_status(current)
        trajectories.append({name: field(current, name) for name in names})
    row = dict(epsilon=epsilon, fields={})
    for name in names:
        difference = (trajectories[0][name] - trajectories[1][name]) / (2 * epsilon)
        product = products[name]
        mask = wet[(...,) + (None,) * (product.ndim - 3)]
        norm = np.linalg.norm(product * mask)
        error = np.linalg.norm((difference - product) * mask)
        row["fields"][name] = dict(
            jvp_norm=float(norm),
            fd_error_norm=float(error),
            relative_error=float(error / max(norm, 1e-30)),
            fd_at_cell=difference[cell].tolist(),
        )
    report["samples"].append(row)
    save()
    print("Measured early epsilon", epsilon, "TKE relative error", row["fields"]["tke"]["relative_error"], flush=True)
report["status"] = "completed"
save()
