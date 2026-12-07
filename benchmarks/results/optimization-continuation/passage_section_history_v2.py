"""Measure aligned transports through two saved prescribed-density paths."""

import json
from pathlib import Path
import time
import traceback

import numpy as np

from passage_aligned_section_v2 import LD, ROOT, checked, sha256

PREFIX = "passage-section-history-v2"
NAMES = ("eastward", "westward", "net", "paired")


def saved_file(item):
    path = Path(item["path"])
    return checked(ROOT / path.parent.name / path.name, item["sha256"])


def reconstruct(run, spec, expected_area):
    tolerance = dict(rtol=spec["oracle_rtol"], atol=spec["oracle_atol_sv"])
    n_steps = spec["horizon_steps"]
    assert run["dt_seconds"] == spec["dt_seconds"]
    assert [sample["step"] for sample in run["samples"]] == list(range(1, n_steps + 1))
    with np.load(saved_file(run["initial"]), allow_pickle=False) as initial:
        faces = [int(np.flatnonzero(initial["xu"] == x).item()) for x in spec["sections_m"]]
        face_area = initial["dyt"][None, 2:-2, None].astype(LD) * initial["dzt"].astype(LD)
        face_area = face_area * initial["hfacU"][faces, 2:-2]
        np.testing.assert_array_equal(face_area.sum(axis=(1, 2)), expected_area)
    with np.load(saved_file(run["endpoint"]), allow_pickle=False) as endpoint:
        terminal_u = endpoint["u"][..., int(endpoint["tau"])]
    fluxes = []
    with np.load(saved_file(run["work_velocity_archive"]), allow_pickle=False) as velocities:
        for step in range(n_steps):
            u = velocities[f"u-{step:03d}"]
            if step == n_steps - 1:
                np.testing.assert_array_equal(u, terminal_u)
            transport = u[faces, 2:-2].astype(LD) * face_area / 1e6
            net, gross = transport.sum(axis=(1, 2)), abs(transport).sum(axis=(1, 2))
            east = (gross + net) / 2
            west = (gross - net) / 2
            np.testing.assert_allclose(east, np.maximum(transport, 0).sum(axis=(1, 2)), **tolerance)
            np.testing.assert_allclose(west, np.maximum(-transport, 0).sum(axis=(1, 2)), **tolerance)
            fluxes.append(np.stack((east, west, net, np.minimum(east, west)), axis=-1))
    result = np.asarray(fluxes, dtype=float)
    np.testing.assert_allclose(result[:, 0], [row["flow_sv"][:4] for row in run["samples"]], **tolerance)
    np.testing.assert_allclose(result[-1, 0], run["flow_sv"][:4], **tolerance)
    return result, face_area


def summarize(coarse, fine, spec):
    select = [0, 1, 3]
    numerator = abs(coarse[:, :, select] - fine[:, :, select])
    denominator = fine[:, :, select]
    tolerance = np.where(denominator == 0, spec["oracle_atol_sv"], spec["relative_error_gate"] * denominator)
    passes = np.all(numerator <= tolerance, axis=-1)
    window = passes[-spec["final_window_steps"] :]
    final = {}
    for column, x in enumerate(spec["sections_m"]):
        failures = np.flatnonzero(~passes[:, column])
        final[str(x)] = dict(
            final_step_passes=bool(passes[-1, column]),
            passing_final_hour_steps=int(window[:, column].sum()),
            trailing_consecutive_passing_steps=int(len(passes) - 1 - failures[-1]) if failures.size else len(passes),
            coarse_terminal=dict(zip(NAMES, coarse[-1, column].tolist())),
            fine_terminal=dict(zip(NAMES, fine[-1, column].tolist())),
            terminal_relative_error={
                NAMES[index]: (
                    float(numerator[-1, column, lane] / denominator[-1, column, lane])
                    if denominator[-1, column, lane] > 0
                    else None
                )
                for lane, index in enumerate(select)
            },
        )
    return dict(
        summaries=final,
        persistent_midpoint_advantage=bool(np.all(window[:, 1] & ~(window[:, 0] & window[:, 2]))),
        comparisons_pass=passes.tolist(),
        coarse_flux_sv=coarse.tolist(),
        fine_flux_sv=fine.tolist(),
    )


def analyze(spec):
    coupled = json.loads(checked(ROOT / spec["coupled_reference"], spec["coupled_reference_sha256"]).read_text())
    assert coupled["status"] == "verified_saved_sections"
    report, force_inputs = {}, []
    for name, item in spec["parents"].items():
        checked(ROOT / item["verification"], item["verification_sha256"])
        parent = json.loads(checked(ROOT / item["report"], item["report_sha256"]).read_text())
        assert parent["status"] == "measured"
        coarse, fine = sorted(parent["runs"], key=lambda row: row["horizontal_refinement"])
        assert (coarse["horizontal_refinement"], fine["horizontal_refinement"]) == (2, 4)
        assert coarse["vertical_refinement"] == fine["vertical_refinement"] == 2
        force_inputs.append(
            [
                (row["external_density_sha256"], row["fixed_pressure_sha256"], row["body_force_work_inputs"])
                for row in (coarse, fine)
            ]
        )
        geometries = coupled["families"]["smooth"]
        coarse_expected, fine_expected = (
            [geometries[grid]["sections"][str(x)]["entire"]["area_m2"] for x in spec["sections_m"]]
            for grid in ("coarse", "fine")
        )
        coarse_values, coarse_area = reconstruct(coarse, spec, coarse_expected)
        fine_values, fine_area = reconstruct(fine, spec, fine_expected)
        sections, transverse, depth = coarse_area.shape
        np.testing.assert_array_equal(fine_area.reshape(sections, transverse, 2, depth).sum(axis=2), coarse_area)
        report[name] = summarize(coarse_values, fine_values, spec)
    for base, intervention in zip(*force_inputs, strict=True):
        assert base[:2] == intervention[:2]
        with np.load(saved_file(base[2]), allow_pickle=False) as before, np.load(
            saved_file(intervention[2]), allow_pickle=False
        ) as after:
            assert before.files == after.files
            for name in before.files:
                np.testing.assert_array_equal(before[name], after[name], strict=True)
    return dict(status="verified_section_histories", families=report, force_inputs=force_inputs)


def main():
    spec_path = ROOT / f"{PREFIX}-specification.json"
    output = ROOT / f"{PREFIX}.json"
    assert not output.exists()
    started = time.monotonic()
    try:
        result = analyze(json.loads(spec_path.read_text()))
    except Exception:
        result = dict(status="failed", traceback=traceback.format_exc())
    result.update(
        model_calls=0,
        ad_calls=0,
        gpu_calls=0,
        seconds=time.monotonic() - started,
        specification_sha256=sha256(spec_path),
        producer_sha256=sha256(Path(__file__)),
    )
    with output.open("x") as destination:
        json.dump(result, destination, indent=2)
        destination.write("\n")
    if result["status"] == "failed":
        print(result["traceback"])
    else:
        for family, row in result["families"].items():
            print(
                json.dumps(
                    dict(family=family, summaries=row["summaries"], persistent=row["persistent_midpoint_advantage"])
                )
            )
    return int(result["status"] != "verified_section_histories")


if __name__ == "__main__":
    raise SystemExit(main())
