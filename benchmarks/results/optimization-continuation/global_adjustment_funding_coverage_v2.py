"""Bound the support of negative projected implicit TKE column budgets."""

import hashlib
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-funding-coverage-v2"
LD = np.longdouble


def load(value):
    return json.loads(checked(value).read_text())


def proof_sources(preparation, spec):
    settings = preparation["model_settings"]
    assert settings["enable_partial_cells"] and not settings["enable_tke_positive_diffusion"]
    assert settings["tke_mxl_choice"] == 2 and settings["mxl_min"] > 0
    with ZipFile(checked(spec["archived_source"])) as snapshot:
        for name in ("veros/core/geometry.py", "veros/core/tke.py"):
            code = snapshot.read(name)
            assert hashlib.sha256(code).hexdigest() == preparation["provenance"]["source_sha256"][name]
        geometry = snapshot.read("veros/core/geometry.py").decode()
        tke = snapshot.read("veros/core/tke.py").decode()
        assert "nominal - npx.maximum(-vs.ht[..., None] - vs.zt, 0)" in geometry
        assert "vs.mxl = npx.maximum(vs.mxl, settings.mxl_min)" in tke
        assert "dt_tke = settings.dt_mom" in tke
        assert "at[2:-2, 2:-2, -1, vs.taup1], npx.maximum(0.0, vs.tke" in tke
    return settings


def main():
    began = time.monotonic()
    spec_ref = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(spec_ref)
    checked(spec["producer"])
    screening = load(spec["two_column_screen"])
    projection = load(spec["projected_replay"])
    observed = load(projection["report"])
    prep = load(spec["preparation"])
    settings = proof_sources(prep, spec)
    assert screening["focal_fixed_source_positivity_feasible"] is False
    assert projection["projected_input_negative_coordinates"] == 0
    layout = next(item for item in prep["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json")
    fields = load(layout)["fields"]
    extents, start = {}, 0
    for field in fields:
        end = start + field["coordinates"]
        extents[field["field"]] = (slice(start, end), LD(str(field["physical_scale"])))
        start = end

    with np.load(checked(spec["phase_arrays"]), allow_pickle=False) as phase:
        wet = phase["maskW"][2:-2, 2:-2]
        tracers = phase["maskT"][2:-2, 2:-2]
        area = phase["area_t"][2:-2, 2:-2].astype(LD)
        nominal = phase["dzw"].astype(LD)
        nominal[-1] /= 2
    assert (nominal > 0).all() and (area > 0).all()
    np.testing.assert_array_equal(wet, tracers)
    assert np.all(np.diff(wet.astype(int), axis=2) >= 0)
    # A partial floor can reduce the lowest occupied W thickness. Higher
    # levels are entirely above the floor and have their nominal widths.
    guaranteed_full = wet & (np.cumsum(wet, axis=2) > 1)
    ocean = wet.any(axis=2)

    def history(values, name):
        extent, scale = extents[name]
        return values[extent].reshape(*wet.shape, 3).astype(LD) * scale

    original = prep["samples"][-1]["packed_state"]
    with np.load(checked(original), allow_pickle=False) as prior, np.load(checked(observed["projected_map"]), allow_pickle=False) as mapped:
        original_tke = history(prior["state"], "tke")[..., 0]
        old_tendency = history(prior["state"], "dtke")[..., 1]
        new_tendency = history(mapped["value"], "dtke")[..., 1]
        final_tke = history(mapped["value"], "tke")[..., 0]
    input_tke = np.maximum(original_tke, 0)
    empty = ocean & ~np.any(input_tke > 0, axis=2)
    ab = LD(str(settings["AB_eps"]))
    after_implicit_and_surface_clamp = final_tke - settings["dt_tracer"] * (
        (LD("1.5") + ab) * new_tendency - (LD(".5") + ab) * old_tendency)
    assert np.min(after_implicit_and_surface_clamp[..., -1][ocean]) >= -spec["reconstruction_error_bound_m2_per_s2"]
    damping_limit = settings["dt_mom"] * settings["c_eps"] * np.sqrt(input_tke) / settings["mxl_min"]
    rho0 = LD(str(load(spec["phase_native"])["settings"]["rho_0"]))

    def bound(margin):
        maximum = after_implicit_and_surface_clamp + LD(str(margin))
        # Closed diffusion drops out after weighting each row by occupied volume.
        # Positive contributions may use the largest allowed damping and width.
        # Ignore negative contributions in the floor cell and ignore damping
        # on all other negative contributions to keep this an upper bound.
        positives = nominal * np.maximum(maximum, 0) * (1 + damping_limit) * wet
        negatives = nominal * np.minimum(maximum, 0) * guaranteed_full
        return np.sum(positives + negatives, axis=2) * area * rho0

    primary = bound(spec["reconstruction_error_bound_m2_per_s2"])
    wider = bound(10 * spec["reconstruction_error_bound_m2_per_s2"])
    failed = ocean & (primary < 0)
    wider_failed = ocean & (wider < 0)
    assert np.all(~wider_failed | failed)
    positions = observed["columns"]
    for i, label in enumerate(("focal", "comparison")):
        x, y = positions[i]
        assert primary[x, y] >= screening["columns"][label]["net_rhs_equivalent_J"]
    focal_index = tuple(positions[0])
    assert failed[focal_index] and empty[focal_index]
    assert not failed[tuple(positions[1])]
    result = dict(status="verified_conservative_global_funding_support", wet_columns=int(ocean.sum()),
        all_zero_input_columns=int(empty.sum()), certified_negative_rhs_columns=int(failed.sum()),
        certified_negative_rhs_all_zero_input_columns=int((failed & empty).sum()),
        count_with_tenfold_roundoff_bound=int(wider_failed.sum()),
        nonnegative_input_geometry_scope="A partial lowest W cell may reduce its width. The bound uses only guaranteed full negative contributions above that cell.",
        guaranteed_deficit_energy_equivalent_J=float(-np.sum(primary[failed])),
        minimum_rhs_upper_bound_equivalent_J=float(primary[failed].min()),
        focal_rhs_upper_bound_equivalent_J=float(primary[focal_index]),
        certified_owned_horizontal_indices=np.argwhere(failed).tolist(),
        scope="Sufficient support bound at one projected archived input. The integrated RHS cannot be made nonnegative by conservative column redistribution and nonnegative damping alone at these certified columns. The unclassified columns require separate evidence.",
        original_root_accepted=False, global_policy_admitted=False, ordinary_steps=0, AD_calls=0, optimization_calls=0,
        specification=spec_ref, producer=ref(__file__), host_seconds=time.monotonic() - began)
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
