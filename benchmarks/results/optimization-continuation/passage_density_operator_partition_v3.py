"""Split saved hydrostatic discrepancies into density and stencil differences."""

import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from passage_terminal_force_partition import hydrostatic_section, depth_mean

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "passage-density-operator-partition-specification-v3.json"
OUTPUT = ROOT / "passage-density-operator-partition-v3.json"
LD = np.longdouble


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def restrict_density(coarse, fine, coarse_slot, fine_slot):
    rho = fine["rho"][..., fine_slot].astype(LD)
    fine_volume = (fine["area_t"][..., None].astype(LD) * fine["dzt"].astype(LD)
                   * fine["hfacT"].astype(LD))[2:-2, 2:-2]
    coarse_volume = (coarse["area_t"][..., None].astype(LD) * coarse["dzt"].astype(LD)
                     * coarse["hfacT"].astype(LD))[2:-2, 2:-2]
    nx, ny, nz = coarse_volume.shape
    assert fine_volume.shape == (2 * nx, 2 * ny, nz)
    summed_volume = fine_volume.reshape(nx, 2, ny, 2, nz).sum(axis=(1, 3))
    np.testing.assert_allclose(summed_volume, coarse_volume, rtol=1e-14, atol=1e-12)
    inventory = (rho[2:-2, 2:-2] * fine_volume).reshape(nx, 2, ny, 2, nz).sum(axis=(1, 3))
    mapped = inventory / np.where(coarse_volume > 0, coarse_volume, 1)
    remainder = abs(np.sum(mapped * coarse_volume) - np.sum(rho[2:-2, 2:-2] * fine_volume))
    scale = np.sum(abs(rho[2:-2, 2:-2]) * fine_volume)
    assert remainder <= LD("1e-13") * scale
    replacement = coarse["rho"].astype(LD)
    replacement[2:-2, 2:-2, :, coarse_slot] = mapped
    fields = {name: coarse[name] for name in ("dzt", "hfacT", "hfacU", "zw", "dxu", "cost", "maskU")}
    fields["rho"] = replacement
    return fields, float(remainder / scale)


def summarize(total, components, area):
    modes = []
    for mode in ("full", "vertical_shear"):
        transform = lambda value: value - depth_mean(value, area) if mode == "vertical_shear" else value
        target = transform(total)
        square = np.sum(target**2 * area)
        entries = []
        for name, value in components.items():
            value = transform(value)
            entries.append(dict(component=name,
                weighted_RMS_m_s2=float(np.sqrt(np.sum(value**2 * area) / np.sum(area))),
                signed_projection_fraction=None if square == 0 else float(np.sum(value * target * area) / square)))
        if square:
            np.testing.assert_allclose(sum(item["signed_projection_fraction"] for item in entries), 1., rtol=1e-8, atol=1e-8)
        modes.append(dict(mode=mode, total_weighted_RMS_m_s2=float(np.sqrt(square / np.sum(area))), components=entries))
    return modes


def main():
    started = time.perf_counter()
    assert not OUTPUT.exists()
    spec = json.loads(SPEC_PATH.read_text())
    report = dict(status="running", version=3, producer=ref(__file__), specification=ref(SPEC_PATH),
        checks=[], families=[], model_calls=0, AD_calls=0, GPU_calls=0,
        original_failures_retained=True, original_smooth_transport_gate_passes=False)

    def save():
        report["seconds"] = time.perf_counter() - started
        OUTPUT.write_text(json.dumps(report, indent=2) + "\n")

    def require(name, left, right, *, rtol=1e-10, atol=1e-12):
        passed = bool(np.allclose(left, right, rtol=rtol, atol=atol))
        report["checks"].append(dict(name=name, passed=passed, maximum_absolute_difference=float(np.max(abs(np.asarray(left) - np.asarray(right))))))
        save()
        assert passed, name

    save()
    try:
        for item in spec["source_dependencies"]:
            checked(item)
        force_partition = json.loads(checked(spec["force_partition"]).read_text())
        assert force_partition["status"] == "verified"
        prior = json.loads(checked(spec["prior_failed_report"]).read_text())
        assert prior["status"] == "failed" and prior["error"] == "KeyError: 'sharp_report'"
        assert len(prior["families"]) == 1 and prior["families"][0]["family"] == "smooth"
        assert [record["record"] for record in prior["families"][0]["records"]] == [
            "initial", "preceding_terminal_input", "last_terminal_input"]
        assert len(prior["families"][0]["AB_terminal_hydrostatic_partition"]) == 2
        assert all(check["passed"] for check in prior["checks"])
        assert prior["checks"][-1]["name"] == "smooth vertical_shear prior hydrostatic difference replay"
        checked(prior["producer"])
        checked(prior["specification"])
        report["reused_completed_smooth_family"] = spec["prior_failed_report"]
        report["families"].append(prior["families"][0])
        report["checks"].extend(prior["checks"])
        save()
        for family in ("sharp",):
            original = json.loads(checked(spec["smooth_report" if family == "smooth" else "axis_report"]).read_text())
            rows = [next(row for row in original["runs"] if row["horizontal_refinement"] == h
                         and row["vertical_refinement"] == 2) for h in (2, 4)]
            cfg = rows[0]["settings"]
            assert cfg["eq_of_state_type"] == 1 and not cfg["coord_degree"]
            histories = []
            data = {}
            family_report = dict(family=family, records=histories)
            report["families"].append(family_report)
            for record, slot_name, snapshot in (("initial", "tau", "initial"),
                    ("preceding_terminal_input", "taup1", "endpoint"), ("last_terminal_input", "taum1", "endpoint")):
                with np.load(checked(rows[0][snapshot])) as coarse, np.load(checked(rows[1][snapshot])) as fine:
                    cs, fs = int(coarse[slot_name]), int(fine[slot_name])
                    require(family + " common vertical widths", coarse["dzt"], fine["dzt"], rtol=0, atol=0)
                    require(family + " common vertical tops", coarse["zw"], fine["zw"], rtol=0, atol=0)
                    cf, ff = 13, 25
                    area = (coarse["dyt"][2:-2, None] * coarse["dzt"] * coarse["hfacU"][cf, 2:-2]).astype(LD)
                    fine_area = (fine["dyt"][2:-2, None] * fine["dzt"] * fine["hfacU"][ff, 2:-2]).astype(LD)
                    weights = fine_area.reshape(area.shape[0], 2, area.shape[1])
                    require(family + " common physical face area", weights.sum(axis=1), area, rtol=0, atol=1e-12)
                    force_coarse = hydrostatic_section(coarse, cs, cf, cfg)
                    force_fine = hydrostatic_section(fine, fs, ff, rows[1]["settings"])
                    restricted_force = (force_fine.reshape(weights.shape) * weights).sum(axis=1) / np.where(area > 0, area, 1)
                    mapped, inventory_error = restrict_density(coarse, fine, cs, fs)
                    force_mapped = hydrostatic_section(mapped, cs, cf, cfg)
                    difference = restricted_force - force_coarse
                    state = force_mapped - force_coarse
                    operator = restricted_force - force_mapped
                    require(family + " " + record + " exact density/operator partition", state + operator, difference)
                    histories.append(dict(record=record, coarse_source=rows[0][snapshot], fine_source=rows[1][snapshot],
                        source_slots=[cs, fs], relative_density_inventory_restriction_error=inventory_error,
                        projections=summarize(difference, dict(represented_density_state=state, same_restricted_field_operator=operator), area)))
                    data[record] = dict(total=difference, state=state, operator=operator, area=area)
            current, previous = data["last_terminal_input"], data["preceding_terminal_input"]
            ab = LD(str(cfg["AB_eps"]))
            combined = {name: (LD("1.5") + ab) * current[name] - (LD("0.5") + ab) * previous[name]
                        for name in ("total", "state", "operator")}
            require(family + " AB density/operator partition", combined["state"] + combined["operator"], combined["total"])
            family_report["AB_terminal_hydrostatic_partition"] = summarize(combined["total"],
                dict(represented_density_state=combined["state"], same_restricted_field_operator=combined["operator"]), current["area"])
            measured = next(row for row in force_partition["comparisons"] if row["family"] == family)
            for mode, values in zip(("full", "vertical_shear"), family_report["AB_terminal_hydrostatic_partition"]):
                expected = next(item for item in next(row for row in measured["projections"] if row["mode"] == mode)["components"]
                                if item["component"] == "hydrostatic")["weighted_RMS_difference_m_s2"]
                require(family + " " + mode + " prior hydrostatic difference replay", values["total_weighted_RMS_m_s2"], expected)
            save()
        assert [family["family"] for family in report["families"]] == ["smooth", "sharp"]
        report.update(status="verified",
            decision="Interpret this explicit coarse-reference operator decomposition only. The density-state and same-field stencil contributions add exactly but do not provide unique continuum or full-trajectory causal attribution. Preserve original transport-refinement failures.",
            scope="Conservative restriction of saved physical density averages and independent Gaussian hydrostatic quadrature at initial and two terminal history levels. No model integration, AD, GPU work, tolerance change, fitting or adopted physical formulation.")
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    finally:
        save()
    print(json.dumps(dict(status=report["status"], seconds=report["seconds"], families=report["families"])))


if __name__ == "__main__":
    main()
