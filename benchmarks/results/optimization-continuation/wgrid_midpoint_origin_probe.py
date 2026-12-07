"""Separate midpoint drift and local secant errors on the frozen W-grid pilot."""

from pathlib import Path
import hashlib
import json
import sys
import time

root = Path(__file__).parent
parent = root / "wgrid-global-frontier/products.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "measured" and prior["stopped_day"] == 4
directory = root / "wgrid-midpoint-origin-probe"
assert not directory.exists()
directory.mkdir()
physics = parent.parent / "physics"
for name, digest in prior["provenance"]["source_sha256"].items():
    assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
sys.path.insert(0, str(physics.resolve()))
from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


report = dict(
    status="running",
    producer=reference(Path(__file__)),
    parent=reference(parent),
    config=prior["config"],
    inputs=[],
    pairs=[],
    tangent_scale_sweep=[],
    scope="Frozen corrected-W-grid CPU day-two to day-three diagnostic. Recentring preserves the incoming secant while removing its midpoint displacement. No full-horizon acceptance or production intervention.",
)
output = directory / "products.json"


def save():
    report["seconds"] = time.perf_counter() - started
    output.write_text(json.dumps(report, indent=2) + "\n")


save()
report["provenance"] = collect(report["config"], source_directory=directory / "sources")
assert report["provenance"]["source_sha256"] == prior["provenance"]["source_sha256"]
ocean = ResearchOcean(report["config"], CASES["perturbation_trajectory"])
initial = Path(prior["parent"]["path"])
original = json.loads(initial.read_text())
assert reference(initial)["sha256"] == prior["parent"]["sha256"]
snapshot = Path(original["initial_snapshot"]["path"])
assert reference(snapshot)["sha256"] == original["initial_snapshot"]["sha256"]
report["inputs"].append(reference(snapshot))
with np.load(snapshot) as data:
    fields = set(data.files) - {"failure_code", "failed_iteration"}
    assert fields == set(ocean.initial.variables.fields())
    ocean.initial = ocean.prepared.replace_variables(
        ocean.initial, **{name: jnp.asarray(data[name]) for name in fields}
    )
    ocean.initial = ocean.initial._replace(
        failure_code=jnp.asarray(data["failure_code"]), failed_iteration=jnp.asarray(data["failed_iteration"])
    )
provider = Response(ocean, (2, 3, 6, 7), report["config"]).finite_provider()
provider.activate("tangent")
point = jnp.zeros(4)
direction = jnp.arange(1, 5, dtype=point.dtype) / jnp.sqrt(30.0)
template, parameters = provider.controls(point, 0, 0)
_, (dt, dp) = jax.jvp(lambda z: provider.controls(z, 0, 0), (point,), (direction,))


def restore(ref, tangent=False):
    path = Path(ref["path"])
    assert reference(path)["sha256"] == ref["sha256"]
    report["inputs"].append(reference(path))
    with np.load(path) as data:
        values = {n: jnp.asarray(data[n]) for n in template.variables.fields()}
        carry = ocean.prepared.replace_variables(template, **values)
        if "failure_code" in data:
            carry = carry._replace(
                failure_code=jnp.asarray(data["failure_code"]), failed_iteration=jnp.asarray(data["failed_iteration"])
            )
        if tangent:
            changes = {
                n: jnp.asarray(data["tangent_" + n]) for n, v in dt.variables.items() if v.dtype != jax.dtypes.float0
            }
            return carry, ocean.prepared.replace_variables(dt, **changes)
    return carry


base, tangent = template, dt
for _ in range(2):
    _, next_dc = provider.tangent_step(base, parameters, tangent, dp)
    base = ocean.prepared.step(base, parameters=parameters)[0]
    tangent = next_dc
ref3 = next(r for r in prior["snapshots"] if Path(r["path"]).name == "state-3-base.npz")
next_base, next_tangent = restore(ref3, True)
actual_next, _ = ocean.prepared.step(base, parameters=parameters)
_, actual_tangent = provider.tangent_step(base, parameters, tangent, dp)
for name in ("temp", "salt", "u", "v", "tke"):
    np.testing.assert_array_equal(getattr(actual_next.variables, name), getattr(next_base.variables, name))
    np.testing.assert_allclose(
        getattr(actual_tangent.variables, name), getattr(next_tangent.variables, name), rtol=1e-12, atol=1e-15
    )
report["reproduces_saved_primal_and_tangent"] = True


def secant(plus, minus, epsilon):
    def leaf(a, b):
        if jnp.issubdtype(a.dtype, jnp.inexact):
            return (a - b) / (2 * epsilon)
        np.testing.assert_array_equal(a, b)
        return np.zeros(a.shape, dtype=jax.dtypes.float0)

    return jax.tree.map(leaf, plus, minus)


def shifted(origin, delta, factor):
    return jax.tree.map(lambda a, b: a + factor * b if jnp.issubdtype(a.dtype, jnp.inexact) else a, origin, delta)


def midpoint(a, b):
    return jax.tree.map(lambda x, y: 0.5 * x + 0.5 * y if jnp.issubdtype(x.dtype, jnp.inexact) else x, a, b)


def compare(product, expected):
    result = dict(fields={}, linear_observation_projection={})
    for name, mask in (("temp", "maskT"), ("salt", "maskT"), ("tke", "maskW")):
        wet = np.asarray(getattr(next_base.variables, mask)[2:-2, 2:-2]).astype(bool)
        a = np.asarray(getattr(product.variables, name)[2:-2, 2:-2, :, next_base.variables.tau])[wet]
        b = np.asarray(getattr(expected.variables, name)[2:-2, 2:-2, :, next_base.variables.tau])[wet]
        result["fields"][name] = dict(
            norm=float(np.linalg.norm(a)),
            reference_norm=float(np.linalg.norm(b)),
            error_norm=float(np.linalg.norm(a - b)),
            relative_error=float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)),
        )
    a = jax.jvp(ocean.observe, (next_base,), (product,))[1]
    b = jax.jvp(ocean.observe, (next_base,), (expected,))[1]
    for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
        result["linear_observation_projection"][name] = dict(
            value=float(a[index]),
            reference=float(b[index]),
            passed=bool(np.isclose(a[index], b[index], rtol=2e-3, atol=1e-8)),
        )
    return result


def scalar_difference(plus, minus, epsilon):
    a = (ocean.observe(plus) - ocean.observe(minus)) / (2 * epsilon)
    b = jax.jvp(ocean.observe, (next_base,), (next_tangent,))[1]
    return {
        name: dict(
            difference=float(a[index]),
            tangent=float(b[index]),
            passed=bool(np.isclose(a[index], b[index], rtol=2e-3, atol=1e-8)),
        )
        for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index))
    }


def crossing_count(plus, minus):
    wet = np.asarray(base.variables.maskW[2:-2, 2:-2]).astype(bool)
    p = np.asarray(plus.variables.tke[2:-2, 2:-2, :, base.variables.tau])
    m = np.asarray(minus.variables.tke[2:-2, 2:-2, :, base.variables.tau])
    return int(np.sum(((p > 0) != (m > 0)) & wet))


for index, epsilon in enumerate((1e-5, 3e-6, 1e-6)):
    plus, pp = provider.controls(point + epsilon * direction, 0, 0)
    minus, pm = provider.controls(point - epsilon * direction, 0, 0)
    for _ in range(2):
        plus = ocean.prepared.step(plus, parameters=pp)[0]
        minus = ocean.prepared.step(minus, parameters=pm)[0]
    s, sp = secant(plus, minus, epsilon), secant(pp, pm, epsilon)
    middle, mp = midpoint(plus, minus), midpoint(pp, pm)
    _, linear = provider.tangent_step(base, parameters, s, sp)
    _, linear_at_midpoint = provider.tangent_step(middle, mp, s, sp)
    centred_plus, centred_minus = shifted(base, s, epsilon), shifted(base, s, -epsilon)
    centred_pp, centred_pm = shifted(parameters, sp, epsilon), shifted(parameters, sp, -epsilon)
    out_plus = ocean.prepared.step(centred_plus, parameters=centred_pp)[0]
    out_minus = ocean.prepared.step(centred_minus, parameters=centred_pm)[0]
    for c in (plus, minus, out_plus, out_minus):
        ocean.prepared.check_status(c)
    centred = secant(out_plus, out_minus, epsilon)
    signed = [ocean.prepared.step(plus, parameters=pp)[0], ocean.prepared.step(minus, parameters=pm)[0]]
    expected = prior["measurements"][2]["pairs"][index]["fields"]["tke"]
    observed = compare(secant(*signed, epsilon), next_tangent)["fields"]["tke"]
    np.testing.assert_allclose(observed["relative_error"], expected["relative_error"], rtol=1e-10)
    for label, carry in (("base", base), ("plus", plus), ("minus", minus)):
        path = directory / f"day-2-{label}-{index}.npz"
        np.savez_compressed(
            path,
            **{n: np.asarray(v) for n, v in carry.variables.items()},
            **{"tangent_" + n: np.asarray(v) for n, v in tangent.variables.items() if v.dtype != jax.dtypes.float0},
        )
        report.setdefault("snapshots", []).append(reference(path))
    original_secant = secant(*signed, epsilon)
    row = dict(
        epsilon=epsilon,
        incoming_positivity_crossings=crossing_count(plus, minus),
        recentered_positivity_crossings=crossing_count(centred_plus, centred_minus),
        original_local_defect=compare(original_secant, linear),
        recentered_local_defect=compare(centred, linear),
        original_defect_about_midpoint=compare(original_secant, linear_at_midpoint),
        midpoint_jacobian_change=compare(linear_at_midpoint, linear),
        propagated_incoming_error=compare(linear, next_tangent),
        original_scalar_difference=scalar_difference(*signed, epsilon),
        recentered_scalar_difference=scalar_difference(out_plus, out_minus, epsilon),
    )
    for name in ("temp", "salt", "tke"):
        offset = np.asarray(getattr(middle.variables, name) - getattr(base.variables, name))
        row.setdefault("midpoint_offsets", {})[name] = dict(
            norm=float(np.linalg.norm(offset)), maximum=float(np.max(abs(offset)))
        )
    wet = np.asarray(base.variables.maskW[2:-2, 2:-2]).astype(bool)
    difference = np.asarray(
        original_secant.variables.tke[2:-2, 2:-2, :, next_base.variables.tau]
        - next_tangent.variables.tke[2:-2, 2:-2, :, next_base.variables.tau]
    )
    location = np.unravel_index(np.argmax(abs(difference) * wet), difference.shape)
    row["worst_output_tke_cell"] = dict(index=list(map(int, location)), defect=float(difference[location]))
    for label, carry in (("base", base), ("plus", plus), ("minus", minus)):
        row["worst_output_tke_cell"]["incoming_" + label] = float(
            carry.variables.tke[2:-2, 2:-2, :, base.variables.tau][location]
        )
    row["worst_output_tke_cell"]["incoming_tangent"] = float(
        tangent.variables.tke[2:-2, 2:-2, :, base.variables.tau][location]
    )
    report["pairs"].append(row)
    save()

for epsilon in (1e-4, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7):
    plus, minus = shifted(base, tangent, epsilon), shifted(base, tangent, -epsilon)
    pp, pm = shifted(parameters, dp, epsilon), shifted(parameters, dp, -epsilon)
    out_plus = ocean.prepared.step(plus, parameters=pp)[0]
    out_minus = ocean.prepared.step(minus, parameters=pm)[0]
    for c in (out_plus, out_minus):
        ocean.prepared.check_status(c)
    row = dict(
        epsilon=epsilon,
        incoming_positivity_crossings=crossing_count(plus, minus),
        local_tangent_defect=compare(secant(out_plus, out_minus, epsilon), next_tangent),
        scalar_difference=scalar_difference(out_plus, out_minus, epsilon),
    )
    report["tangent_scale_sweep"].append(row)
    save()

report["status"] = "measured"
save()
print(
    json.dumps(
        dict(
            status=report["status"],
            seconds=report["seconds"],
            tke=[
                dict(
                    epsilon=r["epsilon"],
                    original=r["original_local_defect"]["fields"]["tke"]["relative_error"],
                    recentered=r["recentered_local_defect"]["fields"]["tke"]["relative_error"],
                    midpoint=r["original_defect_about_midpoint"]["fields"]["tke"]["relative_error"],
                )
                for r in report["pairs"]
            ],
        )
    )
)
