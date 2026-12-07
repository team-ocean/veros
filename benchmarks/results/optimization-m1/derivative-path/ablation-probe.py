from pathlib import Path
import sys, time, hashlib, gc, ctypes
from benchmarks.ad_demos.baseline import configure

configure()
import jax, jax.numpy as jnp, numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

variant = sys.argv[1]
changes = (
    {"mxl_min": 0.1}
    if variant == "floor"
    else dict(enable_tke_superbee_advection=False, enable_tke_upwind_advection=True)
)
config = dict(
    setup="global_4deg",
    physics="default",
    mode="study",
    steps=7,
    spinup_steps=360,
    neutral_policy="nonstable",
    ram_checkpoints=16,
    disk_checkpoints=0,
)
root = Path("benchmarks/results/optimization-m1/derivative-path")
path = root / f"ablation-{variant}.json"
started = time.perf_counter()
report = dict(
    status="running",
    config=config,
    changes=changes,
    provenance=collect(config, source_directory=root / "sources"),
    probe_source_snapshot=str(root / "ablation-probe.py"),
    probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    measurements=[],
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(path, report)


save()
stock = ResearchOcean(config, CASES["perturbation_trajectory"])
initial = stock.initial
stock_fields = set(initial.variables.fields())
del stock
jax.clear_caches()
gc.collect()
ctypes.CDLL(None).malloc_trim(0)
from veros.setups.global_4deg import GlobalFourDegreeSetup

original = GlobalFourDegreeSetup.__init__


def initialize(self, *args, override=None, **kwargs):
    override = dict(override or {})
    override.update(changes)
    return original(self, *args, override=override, **kwargs)


GlobalFourDegreeSetup.__init__ = initialize
altered = dict(config, spinup_steps=0)
ocean = ResearchOcean(altered, CASES["perturbation_trajectory"])
assert set(ocean.initial.variables.fields()) == stock_fields
ocean.initial = initial
report.update(
    response_settings=dict(ocean.sim.state.settings.items()),
    preparation="native model for 360 days; identical prepared carry supplied to the altered timestep",
)
save()
response = Response(ocean, (2, 3, 6, 7), altered)
provider = response.finite_provider()
provider.activate("tangent")
point = jnp.zeros(4)
direction = jnp.arange(1, 5, dtype=point.dtype)
direction /= jnp.linalg.norm(direction)
epsilon = 1e-5
(base, p), (dc, dp) = jax.jvp(lambda z: provider.controls(z, 0, 0), (point,), (direction,))
base, p = provider.controls(point, 0, 0)
plus, pp = provider.controls(point + epsilon * direction, 0, 0)
minus, pm = provider.controls(point - epsilon * direction, 0, 0)
wet = np.asarray(base.variables.maskW[2:-2, 2:-2])
cell = (60, 11, 13)
for step in range(1, 8):
    _, dc = provider.tangent_step(base, p, dc, dp)
    base, _ = ocean.prepared.step(base, parameters=p)
    plus, _ = ocean.prepared.step(plus, parameters=pp)
    minus, _ = ocean.prepared.step(minus, parameters=pm)
    for c in (base, plus, minus):
        ocean.prepared.check_status(c)
    a = np.asarray(dc.variables.tke[2:-2, 2:-2, :, base.variables.tau])
    fd = np.asarray(
        (
            plus.variables.tke[2:-2, 2:-2, :, plus.variables.tau]
            - minus.variables.tke[2:-2, 2:-2, :, minus.variables.tau]
        )
        / (2 * epsilon)
    )
    row = dict(
        step=step,
        jvp_norm=float(np.linalg.norm(a * wet)),
        fd_error_norm=float(np.linalg.norm((fd - a) * wet)),
        relative_error=float(np.linalg.norm((fd - a) * wet) / max(np.linalg.norm(a * wet), 1e-30)),
        baseline_at_cell=float(base.variables.tke[2 + cell[0], 2 + cell[1], cell[2], base.variables.tau]),
        jvp_at_cell=float(a[cell]),
        fd_at_cell=float(fd[cell]),
    )
    report["measurements"].append(row)
    save()
    print(variant, step, row["relative_error"], row["jvp_at_cell"], row["fd_at_cell"], flush=True)
report["status"] = "completed"
save()
