"""Independently partition the last saved passage momentum increment."""

import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "passage-terminal-force-partition-specification-v2.json"
OUTPUT = ROOT / "passage-terminal-force-partition-v2.json"
LD = np.longdouble


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def linear_density_columns(rho, thickness, tops):
    """Return column upper-face integrals and independent density secants."""
    wet = thickness > 0
    centers = tops - thickness / 2
    slope = np.zeros_like(rho)
    for k in range(rho.shape[-1]):
        has_below = wet[..., k - 1] & wet[..., k] if k else np.zeros(rho.shape[:-1], dtype=bool)
        has_above = wet[..., k] & wet[..., k + 1] if k + 1 < rho.shape[-1] else np.zeros(rho.shape[:-1], dtype=bool)
        dz_below = centers[..., k] - centers[..., k - 1] if k else np.zeros(rho.shape[:-1], dtype=LD)
        dz_above = centers[..., k + 1] - centers[..., k] if k + 1 < rho.shape[-1] else np.zeros(rho.shape[:-1], dtype=LD)
        below = (rho[..., k] - rho[..., k - 1]) / np.where(has_below, dz_below, 1) if k else np.zeros(rho.shape[:-1], dtype=LD)
        above = (rho[..., k + 1] - rho[..., k]) / np.where(has_above, dz_above, 1) if k + 1 < rho.shape[-1] else np.zeros(rho.shape[:-1], dtype=LD)
        both = has_below & has_above
        centered = (dz_above * below + dz_below * above) / np.where(both, dz_above + dz_below, 1)
        slope[..., k] = np.where(both, centered, np.where(has_below, below, np.where(has_above, above, 0))) * wet[..., k]
    upper = np.zeros_like(rho)
    integral_above = np.zeros(rho.shape[:-1], dtype=LD)
    for k in range(rho.shape[-1] - 1, -1, -1):
        upper[..., k] = integral_above
        integral_above += rho[..., k] * thickness[..., k]
    return upper, slope


def hydrostatic_section(arrays, slot, face, settings):
    rho = arrays["rho"][face:face + 2, 2:-2, :, slot].astype(LD)
    heights = arrays["dzt"].astype(LD) * arrays["hfacT"][face:face + 2, 2:-2].astype(LD)
    face_height = arrays["dzt"].astype(LD) * arrays["hfacU"][face, 2:-2].astype(LD)
    upper, slope = linear_density_columns(rho, heights, arrays["zw"].astype(LD))
    pressure = np.zeros_like(rho)
    # The two Gaussian samples integrate the quadratic pressure profile exactly.
    for fraction in (LD("0.5") - 1 / np.sqrt(LD(12)), LD("0.5") + 1 / np.sqrt(LD(12))):
        distance = face_height * fraction
        pressure += (upper + rho * distance + slope * distance * (heights - distance) / 2) / 2
    gradient = (pressure[1] - pressure[0]) * LD(str(settings["grav"])) / LD(str(settings["rho_0"]))
    return -gradient / LD(arrays["dxu"][face]) / arrays["cost"][2:-2, None].astype(LD) * arrays["maskU"][face, 2:-2]


def advection_section(arrays, slot, face):
    """Evaluate occupied C-grid flux divergence at one zonal section."""
    u, v, w = (arrays[name][..., slot].astype(LD) for name in ("u", "v", "w"))
    mask_u, mask_v, mask_w = (arrays[name] for name in ("maskU", "maskV", "maskW"))
    nominal = arrays["dzt"].astype(LD)
    hu = nominal * np.where(mask_u, arrays["hfacU"], 1)
    hv = nominal * np.where(mask_v, arrays["hfacV"], 1)
    transport_u = u * mask_u * arrays["dyt"][None, :, None].astype(LD) * hu
    transport_v = (v * mask_v * hv * arrays["cosu"][None, :, None].astype(LD)
                   * arrays["dxt"][:, None, None].astype(LD))
    transport_w = w * mask_w * arrays["area_t"][..., None].astype(LD)
    i = face
    east = (u[i, 2:-2] + u[i + 1, 2:-2]) * (transport_u[i, 2:-2] + transport_u[i + 1, 2:-2]) / 4
    west = (u[i - 1, 2:-2] + u[i, 2:-2]) * (transport_u[i - 1, 2:-2] + transport_u[i, 2:-2]) / 4
    north = (u[i, 2:-2] + u[i, 3:-1]) * (transport_v[i + 1, 2:-2] + transport_v[i, 2:-2]) / 4
    south = (u[i, 1:-3] + u[i, 2:-2]) * (transport_v[i + 1, 1:-3] + transport_v[i, 1:-3]) / 4
    vertical_flux = np.zeros_like(east)
    vertical_flux[:, :-1] = ((u[i, 2:-2, 1:] + u[i, 2:-2, :-1])
                             * (transport_w[i, 2:-2, :-1] + transport_w[i + 1, 2:-2, :-1]) / 4)
    below_flux = np.concatenate((np.zeros_like(vertical_flux[:, :1]), vertical_flux[:, :-1]), axis=1)
    volume = hu[i, 2:-2] * arrays["area_u"][i, 2:-2, None].astype(LD)
    return -(east - west + north - south + vertical_flux - below_flux) * mask_u[i, 2:-2] / volume


def depth_mean(values, area):
    denominator = area.sum(axis=1, keepdims=True)
    return np.sum(values * area, axis=1, keepdims=True) / np.where(denominator > 0, denominator, 1)


def component_summary(values, area):
    mean = depth_mean(values, area)
    shear = values - mean
    denominator = area.sum()
    return dict(area_mean_m_s2=float(np.sum(values * area) / denominator),
                weighted_RMS_m_s2=float(np.sqrt(np.sum(values**2 * area) / denominator)),
                vertical_shear_RMS_m_s2=float(np.sqrt(np.sum(shear**2 * area) / denominator)))


def main():
    started = time.perf_counter()
    spec = json.loads(SPEC_PATH.read_text())
    assert not OUTPUT.exists()
    result = dict(status="running", version=2, producer=ref(__file__), specification=ref(SPEC_PATH),
        checks=[], runs=[], comparisons=[], model_calls=0, AD_calls=0, GPU_calls=0,
        original_failures_retained=True, physical_adoption=False)

    def save():
        result["seconds"] = time.perf_counter() - started
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")

    def require(name, actual, expected):
        difference = float(np.max(abs(np.asarray(actual) - np.asarray(expected))))
        passed = bool(np.allclose(actual, expected, rtol=1e-10, atol=1e-12))
        result["checks"].append(dict(name=name, passed=passed, maximum_absolute_difference_m_s2=difference))
        save()
        assert passed, name

    save()
    try:
        checked(spec["prior_specification"])
        diagnosis = json.loads(checked(spec["diagnosis"]).read_text())
        for item in spec["saved_sources"]:
            checked(item)
        fields = {}
        for row in diagnosis["runs"]:
            label = row["label"]
            report_ref = spec["smooth_report"] if label.startswith("smooth") else spec["axis_report"]
            report = json.loads(checked(report_ref).read_text())
            original = next(item for item in report["runs"] if item["horizontal_refinement"] == row["horizontal_refinement"]
                            and item["vertical_refinement"] == 2)
            settings = original["settings"]
            assert settings["eq_of_state_type"] == 1 and not settings["enable_streamfunction"]
            assert not settings["coord_degree"]
            assert settings["enable_partial_cells"] and not settings["enable_momentum_sources"]
            with np.load(checked(row["endpoint"])) as arrays:
                assert not np.any(arrays["coriolis_t"])
                assert not np.any(arrays["surface_taux"]) and not np.any(arrays["surface_tauy"])
                tau, previous, older = (int(arrays[name]) for name in ("tau", "taum1", "taup1"))
                face = 6 * row["horizontal_refinement"] + 1
                area = (arrays["dyt"][2:-2, None] * arrays["dzt"] * arrays["hfacU"][face, 2:-2]).astype(LD)
                history = []
                for slot, name in ((previous, "last_input"), (older, "preceding_input")):
                    hydro = hydrostatic_section(arrays, slot, face, settings)
                    advect = advection_section(arrays, slot, face)
                    raw = arrays["du"][face, 2:-2, :, slot].astype(LD)
                    require(label + " " + name + " raw internal force", hydro + advect, raw)
                    if slot == previous:
                        require(label + " saved du_adv", advect, arrays["du_adv"][face, 2:-2])
                    history.append((hydro, advect, raw))
                ab = LD(str(settings["AB_eps"]))
                components = dict(
                    hydrostatic=(LD("1.5") + ab) * history[0][0] - (LD("0.5") + ab) * history[1][0],
                    advection=(LD("1.5") + ab) * history[0][1] - (LD("0.5") + ab) * history[1][1],
                    mixing=arrays["du_mix"][face, 2:-2].astype(LD),
                    surface_pressure=np.broadcast_to(-(arrays["psi"][face + 1, 2:-2, tau].astype(LD)
                        - arrays["psi"][face, 2:-2, tau].astype(LD))[:, None]
                        / LD(arrays["dxu"][face]), area.shape).copy())
                components["surface_pressure"] *= arrays["maskU"][face, 2:-2]
                observed = (arrays["u"][face, 2:-2, :, tau].astype(LD)
                            - arrays["u"][face, 2:-2, :, previous].astype(LD)) / LD(str(row["dt_seconds"]))
                require(label + " complete momentum increment", sum(components.values()), observed)
                components["total"] = observed
                fields[label] = components, area
                result["runs"].append(dict(label=label, endpoint=row["endpoint"],
                    input_history_slots=[previous, older], output_slot=tau,
                    components={name: component_summary(value, area) for name, value in components.items()},
                    input_force_history=[dict(label=name, hydrostatic=component_summary(h, area), advection=component_summary(a, area))
                        for (h, a, raw), name in zip(history, ("last_input", "preceding_input"))]))
            save()
        for family in ("smooth", "sharp"):
            coarse, area = fields[family + "-h2"]
            fine, fine_area = fields[family + "-h4"]
            weights = fine_area.reshape(area.shape[0], 2, area.shape[1])
            require(family + " conservative face areas", weights.sum(axis=1), area)
            deltas = {}
            for name in coarse:
                matched = np.sum(fine[name].reshape(weights.shape) * weights, axis=1) / np.where(area > 0, area, 1)
                deltas[name] = matched - coarse[name]
            require(family + " partitioned grid difference", sum(value for name, value in deltas.items() if name != "total"), deltas["total"])
            projections = []
            for mode in ("full", "vertical_shear"):
                values = {name: value - depth_mean(value, area) if mode == "vertical_shear" else value for name, value in deltas.items()}
                norm = np.sum(values["total"]**2 * area)
                entries = []
                for name, value in values.items():
                    if name == "total":
                        continue
                    entries.append(dict(component=name, weighted_RMS_difference_m_s2=float(np.sqrt(np.sum(value**2 * area) / np.sum(area))),
                        signed_projection_fraction=float(np.sum(value * values["total"] * area) / norm)))
                np.testing.assert_allclose(sum(row["signed_projection_fraction"] for row in entries), 1., rtol=1e-8, atol=1e-8)
                projections.append(dict(mode=mode, total_difference_RMS_m_s2=float(np.sqrt(norm / np.sum(area))), components=entries))
            result["comparisons"].append(dict(family=family, projections=projections))
            save()
        result.update(status="verified", decision="Interpret only the saved terminal increment. Signed projections include cancellation and can exceed unity. They do not establish full-trajectory causality or clear any original transport-refinement gate.",
            scope="Independent long-double Gaussian hydrostatic pressure and occupied finite-volume momentum-advection reconstruction, two history levels, AB and surface/mixing terms, plus conservative matched-face differences. No new ocean model, derivative, GPU work or physical-policy adoption.")
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    finally:
        save()
    print(json.dumps(dict(status=result["status"], seconds=result["seconds"], comparisons=result["comparisons"])))


if __name__ == "__main__":
    main()
