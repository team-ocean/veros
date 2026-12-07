"""Compare the same physical sections in saved passage trajectories."""

import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-aligned-section-v1"
LD = np.longdouble
DIRECTIONS = ("eastward", "westward", "paired")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checked(path, expected):
    assert sha256(path) == expected, path
    return path


def flux(transport, *, tolerance):
    east = np.maximum(transport, 0).sum(dtype=LD)
    west = np.maximum(-transport, 0).sum(dtype=LD)
    signed = math.fsum(transport.ravel())
    magnitude = math.fsum(map(abs, transport.ravel()))
    np.testing.assert_allclose(
        [east, west], [(magnitude + signed) / 2, (magnitude - signed) / 2], **tolerance
    )
    return dict(
        eastward=float(east),
        westward=float(west),
        net=float(signed),
        paired=float(min(east, west)),
    )


def sections(row, specification, tolerance):
    item = row["endpoint"]
    endpoint = checked(
        ROOT / Path(item["path"]).parent.name / Path(item["path"]).name, item["sha256"]
    )
    assert row["dt_seconds"] == 75
    assert row["settings"]["eq_of_state_type"] == 1
    assert row["settings"]["coord_degree"] is False
    walls = specification["transverse_bounds_m"]
    bands = dict(
        zip(("south_wall", "interior", "north_wall"), zip(walls[:-1], walls[1:]))
    )
    result = {}
    with np.load(endpoint, allow_pickle=False) as saved:
        xu, y, width = saved["xu"], saved["yt"][2:-2], saved["dyt"][2:-2]
        upper, thickness = saved["zw"], saved["dzt"]
        tau, previous = int(saved["tau"]), int(saved["taum1"])
        upper_wet = (upper <= 0) & (
            upper - thickness >= -specification["aperture_depth_m"]
        )
        y_wet = (y >= walls[0]) & (y <= walls[-1])
        area = (
            width[:, None].astype(LD)
            * thickness.astype(LD)
            * (y_wet[:, None] & upper_wet)
        )
        cell_left, cell_right = y - width / 2, y + width / 2
        for boundary in walls:
            assert not np.any(
                (cell_left < boundary) & (cell_right > boundary)
            ), boundary
        for x in specification["sections_m"]:
            (face,) = np.flatnonzero(xu == x)
            assert 2 <= face < len(xu) - 2
            np.testing.assert_array_equal(
                saved["hfacU"][face, 2:-2], y_wet[:, None] & upper_wet
            )
            velocity = saved["u"][face, 2:-2, :, tau].astype(LD)
            assert np.isfinite(velocity).all()
            transport = velocity * area / 1e6
            whole = flux(transport, tolerance=tolerance)
            band_data = {}
            for name, (left, right) in bands.items():
                cells = (cell_left >= left) & (cell_right <= right)
                band_area = float(area[cells].sum())
                assert band_area == (right - left) * specification["aperture_depth_m"]
                band_data[name] = dict(
                    area_m2=band_area, **flux(transport[cells], tolerance=tolerance)
                )
            for name in ("eastward", "westward", "net"):
                np.testing.assert_allclose(
                    sum(band[name] for band in band_data.values()),
                    whole[name],
                    **tolerance,
                )

            west = (slice(2, face + 1), slice(2, -2))
            cell_area = saved["dxt"][west[0], None].astype(LD) * width.astype(LD)
            np.testing.assert_array_equal(cell_area, saved["area_t"][west])
            pressure = saved["psi"][west].astype(LD)
            storage = (
                cell_area
                * saved["maskT"][west + (-1,)]
                * (pressure[..., tau] - pressure[..., previous])
            ).sum()
            storage = float(
                storage / LD(str(row["settings"]["grav"])) / row["dt_seconds"] / 1e6
            )
            residual = storage + whole["net"]
            assert abs(residual) <= specification["validation"]["storage_rtol"] * max(
                whole["eastward"], whole["westward"], abs(storage), 1e-6
            )
            if x == specification["sections_m"][0]:
                assert face == 6 * row["horizontal_refinement"] + 1
                np.testing.assert_allclose(
                    [*whole.values(), storage], row["flow_sv"], **tolerance
                )
            result[x] = dict(
                entire=dict(area_m2=float(area.sum()), **whole),
                **band_data,
                west_storage_sv=storage,
                net_and_storage_residual_sv=residual,
            )
    return dict(
        file=str(endpoint.relative_to(ROOT)), sha256=item["sha256"], sections=result
    )


def compare(coarse, fine):
    result = {}
    for band in ("entire", "south_wall", "interior", "north_wall"):
        assert coarse[band]["area_m2"] == fine[band]["area_m2"]
        differences = {
            name: fine[band][name] - coarse[band][name] for name in DIRECTIONS
        }
        relative_error = {
            name: (
                abs(differences[name]) / fine[band][name] if fine[band][name] else None
            )
            for name in DIRECTIONS
        }
        result[band] = dict(
            fine_minus_coarse_sv=differences, relative_error=relative_error
        )
    return result


def analyze(specification):
    runtime = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        longdouble_mantissa_bits_excluding_leading_bit=np.finfo(LD).nmant,
    )
    assert runtime == specification["runtime"]
    tolerance = dict(
        rtol=specification["validation"]["rtol"],
        atol=specification["validation"]["atol_sv"],
    )
    families = {}
    for family, parent in specification["parents"].items():
        report_path = checked(ROOT / parent["report"], parent["report_sha256"])
        checked(ROOT / parent["verification"], parent["verification_sha256"])
        report = json.loads(report_path.read_text())
        assert report["status"] == "measured"
        ordered = sorted(
            (row for row in report["runs"] if row["vertical_refinement"] == 2),
            key=lambda row: row["horizontal_refinement"],
        )
        assert [row["horizontal_refinement"] for row in ordered] == [2, 4]
        coarse, fine = [sections(row, specification, tolerance) for row in ordered]
        comparisons = {
            x: compare(coarse["sections"][x], fine["sections"][x])
            for x in specification["sections_m"]
        }
        families[family] = dict(coarse=coarse, fine=fine, comparisons=comparisons)

    def fails(band):
        errors = band["relative_error"].values()
        assert all(error is not None for error in errors)
        return max(errors) > specification["section_gate"]

    decisions = {}
    for name, family in families.items():
        comparisons = family["comparisons"]
        failing = [
            x for x, comparison in comparisons.items() if fails(comparison["entire"])
        ]
        assert specification["sections_m"][0] in failing
        decisions[name] = dict(
            failing_entire_sections_m=failing,
            failing_interior_sections_m=[
                x
                for x, comparison in comparisons.items()
                if fails(comparison["interior"])
            ],
        )
    return dict(
        status="verified_saved_sections",
        families=families,
        decisions=decisions,
        runtime=runtime,
    )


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
    print(
        json.dumps(
            {
                name: result[name]
                for name in ("status", "decisions", "traceback")
                if name in result
            }
        )
    )
    return int(result["status"] != "verified_saved_sections")


if __name__ == "__main__":
    sys.exit(main())
