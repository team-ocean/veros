"""Record the daily EKE equation at the second year's largest residual."""

import ast
import json
from pathlib import Path

from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-second-seasonal-eke-witness-v1"


def observe_eke_cell(body, index):
    start = next(
        i
        for i, node in enumerate(body)
        if isinstance(node, ast.Expr) and ast.unparse(node.value).startswith("jax.debug.callback(record_eke_summary,")
    )
    position = tuple(index)
    i, j, k = position
    assert k > 0
    fragment = f"""
witness = {position!r}
x, y, z = witness
native = x + 2, y + 2, z
old_eke = vs.eke[(*native, vs.tau)]
raw_eke = sol[witness]
source_scale = settings.dt_tracer * nominal_width[owned][witness] / interior_width[witness]
damping = settings.dt_tracer * c_int[native] * raw_eke
lower_flux = npx.where(edge_mask[witness], 0, -a_tri[witness] * sol[x, y, z - 1])
upper_flux = -c_tri[witness] * sol[x, y, z + 1]
diagonal = npx.where(edge_mask[witness], b_tri_edge[witness], b_tri[witness])
vertical = lower_flux + upper_flux - (diagonal - 1 - settings.dt_tracer * c_int[native]) * raw_eke
horizontal_increment = horizontal[witness] - raw_eke
advection_increment = settings.dt_tracer * ((1.5 + settings.AB_eps) * vs.deke[(*native, vs.tau)] - (0.5 + settings.AB_eps) * vs.deke[(*native, vs.taum1)])
jax.debug.callback(record_eke_summary, dict(
    raw_minimum=npx.min(npx.where(water_mask, sol, npx.inf)), raw_negative=negative_raw,
    maximum_column_defect=npx.max(npx.abs(column_defect)), signed_isoneutral_charge_j=iso_charge,
    focal_incoming=old_eke, focal_raw=raw_eke, focal_rhs=d_tri[witness], focal_after_horizontal=horizontal[witness], focal_final=output_eke[witness],
    focal_gm=source_scale * vs.K_diss_gm[native], focal_horizontal_friction=source_scale * vs.K_diss_h[native],
    focal_skew=-source_scale * vs.P_diss_skew[native], focal_horizontal_tracer_mixing=-source_scale * vs.P_diss_hmix[native],
    focal_isoneutral=-source_scale * vs.P_diss_iso[native], focal_implicit_damping=-damping,
    focal_implicit_vertical_diffusion=vertical, focal_horizontal_diffusion=horizontal_increment, focal_advection=advection_increment,
    focal_K_iso=vs.K_iso[native], focal_K_gm=vs.K_gm[native]))
"""
    body[start : start + 1] = ast.parse(fragment).body


def patch_annual_driver(text, index):
    needle = "\n\ndef observe_annual_iso(body):"
    assert text.count(needle) == 1
    insert = "\n    from global_adjustment_second_seasonal_eke_witness_v1 import observe_eke_cell\n"
    insert += f"    observe_eke_cell(body, {tuple(index)!r})\n"
    return text.replace(needle, insert + needle)


def patch_surface_driver(text):
    needle = '    annual = checked(spec["annual_driver"]).read_text()'
    assert text.count(needle) == 1
    return text.replace(
        needle,
        "    from global_adjustment_second_seasonal_eke_witness_v1 import patch_annual_driver\n"
        '    annual = patch_annual_driver(checked(spec["annual_driver"]).read_text(), spec["eke_witness_owned_index"])',
    )


def main():
    spec = json.loads((ROOT / (PREFIX + "-specification.json")).read_text())
    checked(spec["producer"])
    audit = json.loads(checked(spec["second_cycle_audit"]).read_text())
    assert audit["second_cycle_residual"]["worst_field"] == "eke"
    assert spec["eke_witness_owned_index"] == audit["residual_spatial_support"]["eke"]["maximum_owned_index"]
    driver = checked(spec["second_cycle_driver"])
    source = driver.read_text()
    replacements = {
        'PREFIX = "global-adjustment-second-seasonal-cycle-v2"': f"PREFIX = {PREFIX!r}",
        "    source = driver.read_text()": "    source = patch_surface_driver(driver.read_text())",
    }
    for old, new in replacements.items():
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    exec(
        compile(source, str(driver), "exec"),
        {
            "__file__": str(Path(__file__).resolve()),
            "__name__": "__main__",
            "patch_surface_driver": patch_surface_driver,
        },
    )


if __name__ == "__main__":
    main()
