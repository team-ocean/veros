"""Check the stock research channel, forcing policy and first-step products."""

from pathlib import Path
import hashlib
import time
import numpy as np

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.geometry_setup import MONTHLY_FIELDS
from veros.core.geometry import wgrid_thickness

root = Path(__file__).parent
output = root / "research-global-channel-corrected-probe.json"
assert not output.exists()
config = dict(setup="global_4deg", physics="default", mode="study", steps=1, spinup_steps=0,
              neutral_policy="default", ram_checkpoints=4, disk_checkpoints=0, device="cpu")
started = time.perf_counter()
report = dict(status="running", phase="setup", config=config, checks=[],
              producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              provenance=collect(config, source_directory=root / (output.stem + "-sources")),
              scope="Stock global default research geometry controls, fixed-reference nearest-ocean monthly forcing, local passage connectivity, relaxed/discrete primal steps, and one-step geometry JVP/VJP/finite differences. No independent refined-grid error provider or full trajectory geometry acceptance.")


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def check(name, passed, detail=None):
    report["checks"].append(dict(name=name, passed=bool(passed), detail=detail))
    save()
    if not passed:
        raise AssertionError(name)


save()
try:
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    reference = ocean.initial.variables
    with __import__("veros.routines", fromlist=["tracing_context"]).tracing_context():
        mask = np.asarray(ocean.sim.wet_geometry_channel(ocean.prepared._make_state(reference), "Panama"))
    cells = np.argwhere(mask)
    check("declared Panama reference cell", np.array_equal(cells, [[69, 22]]), cells.tolist())
    i, j = cells[0] + 2
    donor = [int(reference.geometry_forcing_x[i, j]), int(reference.geometry_forcing_y[i, j])]
    report["passage"] = dict(interior_index=cells[0].tolist(), longitude=float((reference.xt[i] + 180) % 360 - 180),
                             latitude=float(reference.yt[j]), donor_full_index=donor,
                             donor_longitude=float((reference.xt[donor[0]] + 180) % 360 - 180), donor_latitude=float(reference.yt[donor[1]]))
    wet = np.asarray(reference.geometry_reference_wet[2:-2, 2:-2])
    longitude = (np.asarray(reference.xt[2:-2]) + 180) % 360 - 180
    latitude = np.asarray(reference.yt[2:-2])
    region = (longitude[:, None] >= -96) & (longitude[:, None] <= -64) & (latitude[None, :] >= 0) & (latitude[None, :] <= 24)
    labels = np.zeros(wet.shape, int)
    count = 0
    for location in map(tuple, np.argwhere(wet & region)):
        if labels[location]:
            continue
        count += 1
        stack = [location]
        labels[location] = count
        while stack:
            x, y = stack.pop()
            for a, b in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= a < wet.shape[0] and 0 <= b < wet.shape[1] and wet[a, b] and region[a, b] and not labels[a, b]:
                    labels[a, b] = count
                    stack.append((a, b))
    x, y = cells[0]
    neighbors = sorted({int(labels[a, b]) for a, b in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)) if labels[a, b]})
    check("passage joins distinct regional ocean components", len(neighbors) >= 2, neighbors)
    report["phase"] = "controls"
    point = jnp.zeros(4)
    direction = jnp.asarray([1., -2., .5, 3.]) / jnp.sqrt(14.25)

    def controls(z, realized=False):
        return ocean.controls(jnp.zeros(16).at[12:16].set(z), realized=realized)

    controlled = jax.jit(controls)
    relaxed, parameters = controlled(point)
    realized, realized_parameters = jax.jit(lambda z: controls(z, True))(point)
    ocean.prepared.check_status(relaxed)
    ocean.prepared.check_status(realized)
    check("relaxed passage depth", np.isclose(relaxed.variables.ht[i, j], 100.), float(relaxed.variables.ht[i, j]))
    check("discrete passage depth", np.isclose(realized.variables.ht[i, j], 120.), float(realized.variables.ht[i, j]))
    original_wet = np.asarray(reference.geometry_reference_wet)
    for name in MONTHLY_FIELDS:
        old, new = np.asarray(getattr(reference, name)), np.asarray(getattr(relaxed.variables, name))
        check("monthly forcing donor " + name, np.array_equal(new[i, j], old[tuple(donor)]))
        check("original ocean forcing retained " + name, np.array_equal(new[original_wet], old[original_wet]))
    for name in ("research_heat_input", "research_salt_input"):
        check("no input accumulation during geometry " + name, float(getattr(relaxed.variables, name)) == 0)

    def inventory(carry, name):
        vs = carry.variables
        width = vs.dzt * vs.hfacT if name in ("temp", "salt") else wgrid_thickness(ocean.prepared._make_state(vs))
        values = getattr(vs, name)[2:-2, 2:-2]
        return np.asarray(jnp.sum(values * (vs.area_t[2:-2, 2:-2, None] * width[2:-2, 2:-2])[..., None], axis=(0, 1, 2)))

    for name in ("temp", "salt", "tke", "eke"):
        before, after = inventory(ocean.initial, name), inventory(relaxed, name)
        error = float(np.max(abs(after-before)) / max(float(np.max(abs(before))), 1.))
        check("global geometry inventory " + name, error < 2e-12, error)
    report["phase"] = "forward"
    for label, carry, params in (("relaxed", relaxed, parameters), ("discrete", realized, realized_parameters)):
        final = ocean.prepared.step(carry, parameters=params)[0]
        ocean.prepared.check_status(final)
        values = np.asarray(ocean.observe(final))
        check(label + " forward observations finite", np.all(np.isfinite(values)))
        report[label + "_observations"] = values.tolist()
    report["phase"] = "products"
    save()

    def function(z):
        carry, params = controlled(z)
        return ocean.observe(ocean.prepared.step(carry, parameters=params)[0])

    _, tangent = jax.jvp(function, (point,), (direction,))
    seed = jnp.zeros_like(tangent).at[ocean.heat_index].set(1.).at[ocean.amoc_index].set(.2).at[ocean.acc_index].set(.1)
    transpose = jax.vjp(function, point)[1](seed)[0]
    left, right = float(seed @ tangent), float(transpose @ direction)
    error = abs(left-right)/max(abs(left),abs(right),1.)
    check("one-step geometry tangent transpose", np.isfinite(error) and error < 1e-9, dict(jvp=left,vjp=right,error=error))
    report["phase"] = "finite_differences"
    report["finite_differences"] = []
    matches = dict(heat=0, amoc=0, acc=0)
    for epsilon in (1e-4, 1e-5, 1e-6):
        difference = (function(point + epsilon*direction) - function(point-epsilon*direction))/(2*epsilon)
        row = dict(epsilon=epsilon, scalars={})
        for name, index in (("heat",ocean.heat_index),("amoc",ocean.amoc_index),("acc",ocean.acc_index)):
            a, b = float(tangent[index]),float(difference[index])
            passed = bool(np.isclose(a,b,rtol=2e-3,atol=1e-8))
            matches[name] += passed
            row["scalars"][name] = dict(tangent=a,difference=b,passed=passed)
        report["finite_differences"].append(row)
        save()
    for name, count in matches.items():
        report["checks"].append(dict(name="two scalar finite differences " + name, passed=count>=2, detail=count))
    report["status"] = "passed" if all(row["passed"] for row in report["checks"]) else "failed"
except Exception as error:
    report.update(status="error", error=dict(type=type(error).__name__, message=str(error)))
    save()
    raise
save()
print(dict(status=report["status"],seconds=report["seconds"],passage=report["passage"],failed=[r for r in report["checks"] if not r["passed"]]))
