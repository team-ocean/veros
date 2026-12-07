"""Test a frozen stencil correction on held-out times and coarse velocities."""

import ast
from pathlib import Path
import resource
import time

import numpy as np

from passage_stencil_transfer_saved_v1 import column_shear, restrict
from passage_transport_attribution_v1 import LD, ROOT, arrays, close, digest, load
from passage_transport_history_v1 import report_errors
from passage_transport_timing_saved_v1 import flux_history
from published_directional_ordinary_v1 import read, write


PREFIX = "passage-stencil-holdout-saved-v1"
DIRECTIONS = ("zonal", "meridional", "vertical")


def extract(ref, names):
    path = Path(ref["path"])
    assert digest(path) == ref["sha256"]
    nodes = [node for node in ast.parse(path.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    namespace = {"np": np, "LD": LD, "require": require}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), namespace)
    return (namespace[name] for name in names)


def require(name, actual, expected, rtol=1e-10, atol=1e-12):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, err_msg=name)


def flux_metrics(flux):
    east = np.maximum(flux, 0).sum(axis=(-2, -1))
    west = np.maximum(-flux, 0).sum(axis=(-2, -1))
    return np.stack((east, west, np.minimum(east, west)), axis=-1)


def operator_history(rows, static, identity, raw, dt):
    static_spec = load(static["specification"])
    geometry, restrict_uv = extract(static["producer"], ("geometry", "restrict"))
    vertical, directional = extract(static_spec["directional_source"], ("reconstruct_w", "directional"))
    with arrays(raw["fields"][0]) as fields, arrays(raw["fields"][1]) as operator:
        area5, area_fine = fields["h2-area"], fields["h4-area"]
        five_reference = fields["h2-AB-directional"]
        fine_reference = fields["h4-AB-directional"]
        same_field = operator["AB-same-field-operator"]
    with arrays(identity["fields"][1]) as saved:
        area10 = saved["area"]
        heldout_static = sum(saved[f"{name}-10km-minus-5km"] for name in DIRECTIONS)
    lanes = {}
    for row in rows:
        horizontal = row["horizontal_refinement"]
        assert horizontal in (2, 4)
        label = "coarse_velocity" if horizontal == 2 else "fine_velocity"
        with arrays(row["initial"]) as initial:
            native = {name: initial[name] for name in initial.files}
        assert LD(str(row["dt_seconds"])) == dt and row["settings"]["AB_eps"] == rows[0]["settings"]["AB_eps"]
        ab = LD(str(row["settings"]["AB_eps"]))
        grid10 = geometry(native, horizontal)
        grid5 = native if horizontal == 2 else geometry(native, 2)
        for grid, face, expected in ((grid5, 13, area5), (grid10, 7, area10)):
            area = grid["dyt"][2:-2, None].astype(LD) * grid["dzt"].astype(LD) * grid["hfacU"][face, 2:-2]
            np.testing.assert_array_equal(area, expected)

        def tendencies(grid, uv, face):
            values = directional(grid, *uv, vertical(grid, *uv), face)
            return np.stack([values[name] for name in DIRECTIONS])

        u, v = (native[name][..., int(native["tau"])].astype(LD) for name in ("u", "v"))
        old5 = np.zeros_like(five_reference[0])
        old10 = np.zeros((len(DIRECTIONS), *area10.shape), dtype=LD)
        cumulative = np.zeros_like(area10)
        values = []
        with arrays(row["work_velocity_archive"]) as archive:
            for index in range(len(five_reference)):
                uv5 = (u, v) if horizontal == 2 else restrict_uv(grid5, native, u, v, 2)
                uv10 = restrict_uv(grid10, native, u, v, horizontal)
                a5 = tendencies(grid5, uv5, 13)
                a10 = tendencies(grid10, uv10, 7)
                actual5 = (LD("1.5") + ab) * a5 - (LD(".5") + ab) * old5
                actual10 = (LD("1.5") + ab) * a10 - (LD(".5") + ab) * old10
                expected5 = five_reference[index] if horizontal == 2 else np.stack([
                    restrict(term * area_fine, area5) for term in fine_reference[index]
                ]) - same_field[index]
                require(f"{label} 5 km advection at step {index + 1}", actual5, expected5, atol=1e-21)
                cumulative += dt * (actual10.sum(axis=0) - restrict(actual5.sum(axis=0) * area5, area10))
                values.append(column_shear(cumulative, area10))
                old5, old10 = a5, a10
                if index + 1 < len(five_reference):
                    u, v = (archive[f"{name}-{index:03d}"].astype(LD) for name in ("u", "v"))
        lanes[label] = np.asarray(values)
    require("fine-velocity held-out coarse stencil", lanes["fine_velocity"][-1], column_shear(heldout_static, area10),
            atol=5e-16)
    return lanes, area5


def main():
    began = time.monotonic()
    spec_name = f"{PREFIX}-specification.json"
    spec = read(spec_name)
    assert digest(Path(__file__)) == spec["producer_sha256"]
    transfer = load(spec["endpoint_transfer"])
    assert transfer["status"] == "verified_saved_passage_stencil_transfer"
    assert transfer["outcomes"]["fitted_10km_stencil"]["meets_scale"]
    coefficient = LD(str(transfer["training_coefficient"]))
    identity = load(spec["identity"])
    static = load(identity["static_order_evidence"])
    native = load(static["parent"])
    prior, report, coarse, fine = flux_history(spec)
    dt = LD(prior["dt_seconds"])
    assert prior["comparison_fraction"] == spec["comparison_fraction"]
    advection = load(identity["decision_parent"])
    assert load(advection["full_window_budget"])["parent"] == static["parent"]

    fields, area5 = operator_history(native["runs"], static, identity, advection, dt)
    fixed = load(spec["storage_verification"])
    name = "passage-transport-storage-v1-decision.json"
    storage = read(name, fixed["sources"][name])
    coarse_flux = coarse[1:].reshape((-1, *area5.shape))
    target_net = fine[1:].sum(axis=-1)
    target = np.asarray(report["fine_transport_sv"], dtype=LD)
    offset = (target_net - coarse[1:].sum(axis=-1))[:, None, None] * area5 / area5.sum()
    close(flux_metrics(coarse_flux + offset), storage["transport_sv"]["storage_only"])
    start = int(spec["training_end_seconds"] / dt)
    assert 0 < start < len(target) and int(len(target) - start) == 2 * prior["block_steps"]
    results = {}
    for label, saved in fields.items():
        prediction = -coefficient * np.repeat(saved, 2, axis=1) * area5 / LD(1e6)
        total = flux_metrics(coarse_flux + offset + prediction)
        close(total[:, 0] - total[:, 1], target_net)
        if label == "fine_velocity":
            close(total[-1], transfer["outcomes"]["fitted_10km_stencil"]["transport_sv"])
        stats = report_errors(total[start:], target[start:], spec["comparison_fraction"], prior["block_steps"])
        stats["endpoint_relative_errors"] = (abs(total[-1] - target[-1]) / target[-1]).astype(float).tolist()
        stats["endpoint_passes"] = max(stats["endpoint_relative_errors"]) <= spec["comparison_fraction"]
        stats["all_holdout_integrals_pass"] = all(max(row["integrated_relative_errors"]) <= spec["comparison_fraction"]
                                                 for row in stats["blocks"])
        results[label] = stats
    output = ROOT / f"{PREFIX}-decision.json"
    assert not output.exists()
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    assert memory <= spec["memory_mib"]
    write(output, dict(
        status="verified_saved_passage_stencil_holdout", outcomes=results, coefficient=float(coefficient),
        verified_native_operator_rows=2 * prior["steps"], heldout_native_times=len(target) - start,
        cpu_peak_rss_mib=memory, original_coupled_gate_changed=False, new_ocean_steps=0, new_ocean_products=0,
        seconds=time.monotonic()-began, specification_sha256=digest(ROOT / spec_name), producer_sha256=digest(Path(__file__)),
    ))


if __name__ == "__main__":
    main()
