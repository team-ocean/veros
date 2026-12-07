"""Verify the existing positive-part implicit solve inside the frozen day-17 budget."""

from decimal import Decimal as D, localcontext
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from published_directional_ordinary_v1 import read
from published_directional_v1 import ROOT, sha256
from published_inverse_tke_source_saved_v1 import reconstruct
from published_inverse_tke_source_v1 import fixed_evidence
from published_inverse_vertical_column_saved_v1 import exact, solve_dense


PREFIX = "published-inverse-optional-column-v1"


def system(row, nsqr, settings, forcing):
    dt = D(settings["dt_mom"])
    start = row["kbot"] - 1
    thickness = exact(row["dzw"])[start:]
    center, dzt, viscosity, root, length, old, stratification = (
        exact(field)[start:] for field in (row["zt"], row["dzt"], row["kappaM"], row["sqrttke"],
                                          row["mxl"], row["input_tke"], nsqr)
    )
    nominal = (*thickness[:-1], thickness[-1] / 2)
    depth = D.from_float(row["ht"])
    width = [a - max(D(0), -depth - z) if is_wet else a
             for a, z, is_wet in zip(nominal, center, row["maskW"][start:], strict=True)]
    assert min(width) > 0
    alpha, c_eps = (D.from_float(settings[name]) for name in ("alpha_tke", "c_eps"))
    interface = [dt * alpha * (left + right) / (2 * spacing)
                 for left, right, spacing in zip(viscosity[:-1], viscosity[1:], dzt[1:], strict=True)]
    damp = [dt * c_eps * max(sqrt / mxl, (max(D("1e-12"), n2) / 2).sqrt())
            for sqrt, mxl, n2 in zip(root, length, stratification, strict=True)]
    rhs = [h * e + dt * m * q for h, e, m, q in zip(width, old, nominal, forcing[start:], strict=True)]
    rhs[-1] += dt * D.from_float(row["forc_tke_surface"])
    return start, width, interface, damp, rhs


def optional_column(row, nsqr, settings, forcing, native):
    start, width, faces, damp, rhs = system(row, nsqr, settings, forcing)
    zeros = [D(0)]
    below, above = zeros + faces, faces + zeros
    diag = [(a + b) / h for a, b, h in zip(below, above, width, strict=True)]
    lower = [-a / h for a, h in zip(below, width, strict=True)]
    upper = [-b / h for b, h in zip(above, width, strict=True)]
    water = [True] * len(width)
    edge = [True] + [False] * (len(width) - 1)
    args = (lower, [1 + value for value in diag], upper, [v / h for v, h in zip(rhs, width, strict=True)],
            water, edge, [1 + b / h for b, h in zip(above, width, strict=True)], damp)
    raw_native, correction = native(*(np.asarray(x, dtype=bool if i in (4, 5) else float)
                                      .reshape(1, 1, -1) for i, x in enumerate(args)))
    raw_native = np.asarray(raw_native).ravel().copy()
    correction = float(correction.item())
    assert np.isfinite(raw_native).all() and correction >= 0
    raw_native[-1] -= correction
    # Validate the resulting positive set in independent occupied-volume arithmetic.
    active = np.flatnonzero(raw_native > 0).tolist()
    n = len(width)
    operator = [[D(0)] * n for _ in range(n)]
    for i, (h, rate) in enumerate(zip(width, damp, strict=True)):
        operator[i][i] = h * rate + below[i] + above[i]
        if i + 1 < n:
            operator[i][i+1] = operator[i+1][i] = -faces[i]
    restricted = [[operator[i][j] + (width[i] if i == j else 0) for j in active] for i in active]
    solved = solve_dense(restricted, [rhs[i] for i in active])
    positive = [D(0)] * n
    for i, value in zip(active, solved, strict=True):
        assert value > 0
        positive[i] = value
    raw = [(rhs[i] - sum(a * q for a, q in zip(operator[i], positive, strict=True))) / width[i]
           for i in range(n)]
    assert all(abs(max(D(0), value) - q) < D("1e-55") for value, q in zip(raw, positive, strict=True))
    global_balance = sum(h * (e + decay * p) - b for h, e, decay, p, b in zip(width, raw, damp, positive, rhs, strict=True))
    assert abs(global_balance) < D("1e-50")
    err = max(abs(a - b) for a, b in zip(raw, exact(raw_native.tolist()), strict=True))
    raw[-1] = max(D(0), raw[-1])
    dt, eps = D(settings["dt_tracer"]), D.from_float(settings["AB_eps"])
    for i, (current, previous) in enumerate(zip(exact(row["advection_current"])[start:],
                                                exact(row["advection_previous"])[start:], strict=True)):
        raw[i] += dt * ((D("1.5") + eps) * current - (D("0.5") + eps) * previous)
    return raw, err, len(active)


def main(output):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    from benchmarks.ad_demos.baseline import configure

    configure("cpu")
    import jax
    from veros.core import tke_energy

    spec_name = f"{PREFIX}-specification.json"
    spec = read(spec_name)
    prior = read(spec["allocation"], spec["allocation_sha256"])
    original = read(spec["original_source"], spec["original_source_sha256"])
    assert prior["status"] == "verified_domain_bounded_allocation" and original["status"] == "verified_local_sign_gated_source"
    assert sha256(Path(tke_energy.__file__)) == prior["allocation_source_sha256"]
    guard_name = "published-inverse-bounded-allocation-v1-guard.json"
    guard = read(guard_name, prior["sources"][guard_name])
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == guard["public_head"]
    assert not subprocess.check_output(["git", "status", "--porcelain"], text=True)
    evidence = "published-inverse-tke-source-v1-specification.json"
    source_spec = read(evidence, original["sources"][evidence])
    _, _, _, _, _, _, column = fixed_evidence(source_spec)
    raw_name, bounded_name = "published-inverse-tke-source-v1/result.json", "published-inverse-bounded-allocation-v1/result.json"
    raw = read(raw_name, original["sources"][raw_name])
    bounded = read(bounded_name, prior["sources"][bounded_name])
    settings = raw["settings"]
    target = raw["target"]
    cell = target["owned_x"], target["owned_y"]
    native = jax.jit(tke_energy.positive_diffusion_column)
    maximum_error = D(0)
    outcomes = {}
    with localcontext() as context:
        context.prec = 65
        for label, item in raw["paths"].items():
            observed = item["captures"]["17"]
            nsqr = column["paths"][label]["captures"]["17"]["input_nsqr"]
            data = bounded["paths"][label]["array"]
            path = ROOT / data["path"]
            assert sha256(path) == data["sha256"]
            with np.load(path, allow_pickle=False) as archive:
                work = archive["bounded"][cell].tolist()
            outcomes[label] = {}
            for name, row in (("legacy", observed), ("bounded", dict(observed, P_diss_adv=work))):
                start, control, _, _, forcing = reconstruct(row, settings)
                level = raw["level"] - start
                updated, error, active = optional_column(row, nsqr, settings, forcing, native)
                maximum_error = max(maximum_error, error)
                assert maximum_error <= D(str(spec["comparison_atol_j_per_kg"]))
                outcomes[label][name] = dict(legacy_implicit_focal=float(control[level]),
                                              optional_implicit_focal=float(updated[level]),
                                              optional_implicit_active_levels=active,
                                              optional_final_negative_levels=sum(value < 0 for value in updated))
    threshold = prior["focal_threshold_j_per_kg"]
    result = dict(status="verified_optional_frozen_column", paths=outcomes,
                  max_complementarity_error_j_per_kg=float(maximum_error),
                  all_optional_bounded_focal_below_activation=all(row["bounded"]["optional_implicit_focal"] < threshold
                                                                  for row in outcomes.values()),
                  focal_activation_threshold_j_per_kg=threshold,
                  new_ocean_steps=0, new_ocean_products=0, verifier_sha256=sha256(Path(__file__)),
                  sources={name: sha256(ROOT / name) for name in (spec_name, spec["allocation"], spec["original_source"],
                                                                  raw_name, bounded_name, guard_name)})
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["status"], maximum_error, result["all_optional_bounded_focal_below_activation"])
    for label, row in outcomes.items():
        print(label, row)


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
