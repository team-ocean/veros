"""Run one seasonal cycle using the native EKE-linked mixing setting from setup."""

import ast
import json
from pathlib import Path

from global_adjustment_seasonal_eke_observer_v1 import observe_eke
from global_adjustment_seasonal_iso_observer_v1 import observe_isoneutral
from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-linked-annual-v1"


def configure_isoneutral_setup():
    from veros import veros_routine
    from veros.setups.global_4deg import GlobalFourDegreeSetup

    original = GlobalFourDegreeSetup.set_parameter

    @veros_routine
    def linked_parameters(self, state):
        original(self, state)
        state.settings.enable_eke_isopycnal_diffusion = True

    GlobalFourDegreeSetup.set_parameter = linked_parameters


def observe_annual_eke(body):
    observe_eke(body)
    i = next(
        i
        for i, node in enumerate(body)
        if isinstance(node, ast.Expr) and ast.unparse(node.value).startswith("jax.lax.cond(")
    )
    body[i : i + 1] = ast.parse("""
owned = (slice(2, -2), slice(2, -2))
output_eke = vs.eke[owned][..., vs.taup1]
negative_raw = npx.sum(water_mask & (sol < -energy_margin))
negative_final = npx.sum(water_mask & (output_eke < -energy_margin))
column_defect = npx.sum(npx.where(water_mask, interior_width * ((1 + settings.dt_tracer * c_int[owned]) * sol - d_tri), 0), axis=-1)
nominal_volume = vs.area_t[owned][..., None] * nominal_width[owned] * water_mask
iso_charge = npx.sum(vs.P_diss_iso[owned] * nominal_volume) * settings.dt_tracer * settings.rho_0
jax.debug.callback(record_eke_summary, dict(
    raw_minimum=npx.min(npx.where(water_mask, sol, npx.inf)), raw_negative=negative_raw,
    maximum_column_defect=npx.max(npx.abs(column_defect)), signed_isoneutral_charge_j=iso_charge))
jax.lax.cond(npx.any(vs.itt == observed_iterations) | (negative_raw > 0) | (negative_final > 0), record_failure, lambda _: 0, operand=None)
""").body


def observe_annual_iso(body):
    observe_isoneutral(body)
    branch = body[-2]
    assert isinstance(branch, ast.If) and ast.unparse(branch.test) == "iso"
    assert ast.unparse(branch.body[-1].value).startswith("jax.lax.cond(")
    branch.body[-1].value.args[0] = ast.parse("npx.any(vs.itt == observed_iterations)", mode="eval").body


def main():
    spec = json.loads((ROOT / (PREFIX + "-specification.json")).read_text())
    for key in ("producer", "eke_observer_producer", "iso_observer_producer", "matched_intervention"):
        checked(spec[key])
    source = checked(spec["frozen_worker"])
    replacements = {
        'PREFIX = "global-adjustment-seasonal-transfer-v1"': f"PREFIX = {PREFIX!r}",
        "from global_adjustment_seasonal_forcing_v1 import": "from global_adjustment_seasonal_forcing_v3 import",
        "    from veros.core import thermodynamics, tke\n": "    from veros.core import eke, thermodynamics, tke\n"
        "    from veros.core.isoneutral import diffusion as neutral\n",
        '    ocean = ResearchOcean({**parent["config"], "device": "cpu"}, CASES["geometry_seasonal"])': '    configure_isoneutral_setup()\n    ocean = ResearchOcean({**parent["config"], "device": "cpu"}, CASES["geometry_seasonal"])\n'
        "    configured = dict(ocean.sim.state.settings.items())\n"
        '    assert {key: value for key, value in configured.items() if value != settings[key]} == {"enable_eke_isopycnal_diffusion": True}\n'
        '    report["model_setting_changes"] = {"enable_eke_isopycnal_diffusion": True}',
        "    variables = carry.variables\n": "    initial = carry\n    variables = carry.variables\n",
        '            (tke, "integrate_tke_kernel", "veros/core/tke.py", donor_tke, "tke"),': '            (tke, "integrate_tke_kernel", "veros/core/tke.py", donor_tke, "tke"),\n'
        '            (eke, "integrate_eke_kernel", "veros/core/eke.py", observe_annual_eke, "eke_split"),\n'
        '            (neutral, "isoneutral_diffusion_kernel", "veros/core/isoneutral/diffusion.py", observe_annual_iso, "unused_iso"),',
        '        assert set(captures) == {"tke", "tracer", "transport", "advection"}': """        saved_stages = {}
        for name in ("iso_temp", "iso_salt", "eke_split"):
            if name in captures:
                path = ROOT / PREFIX / f"step-{step}-{name}.npz"
                with path.open("xb") as stream:
                    np.savez_compressed(stream, **captures.pop(name))
                assert path.stat().st_size <= spec["budget"]["step_payload_bytes"]
                saved_stages[name] = ref(path)
        eke_summary = {name: float(value) for name, value in captures.pop("eke_summary").items()}
        assert set(captures) == {"tke", "tracer", "transport", "advection"}""",
        '        report["steps"].append(row)': """        row["eke_source_budget"] = eke_summary
        if saved_stages:
            row["source_stages"] = saved_stages
        report["steps"].append(row)""",
        '        elif row["raw_negative_levels"]:': """        elif not np.isfinite(eke_summary["raw_minimum"]) or eke_summary["raw_negative"] > 0:
            row["failure_gate"] = "implicit_eke_source"
        elif eke_summary["maximum_column_defect"] >= 1e-10:
            row["failure_gate"] = "implicit_eke_inventory"
        elif row["raw_negative_levels"]:""",
        '        report["status"] = "completed_seasonal_transfer"': """        report["status"] = "completed_seasonal_transfer"
        final_packed = np.asarray(model.pack_final(carry, initial))
        assert np.isfinite(final_packed).all() and final_packed.shape == projected.shape
        endpoint = ROOT / PREFIX / "annual-endpoint.npz"
        with endpoint.open("xb") as stream:
            np.savez_compressed(stream, state=final_packed, inputs=inputs)
        assert endpoint.stat().st_size <= spec["budget"]["endpoint_payload_bytes"]
        residual = float(np.max(np.abs(final_packed - projected)))
        report["annual_endpoint"] = ref(endpoint)
        report["annual_residual"] = residual
        report["original_root_residual_threshold"] = spec["original_root_residual_threshold"]
        report["original_root_residual_passed"] = residual < spec["original_root_residual_threshold"]""",
        'jax=jax, record_transport=receive("transport"), post_solve_donor=post_solve_donor, substeps=substeps': 'jax=jax, record_transport=receive("transport"), post_solve_donor=post_solve_donor, substeps=substeps,\n'
        '        observed_iterations=jnp.asarray([step+2 for step in spec["payload_steps"]]), record_temp=receive("iso_temp"), record_salt=receive("iso_salt"),\n'
        '        witness_index=tuple(x+2 for x in spec["witness_owned_index"][:2]), record_eke_summary=receive("eke_summary"), energy_margin=spec["sign_margin_m2_s2"]',
    }
    derived = source.read_text()
    for old, new in replacements.items():
        assert derived.count(old) == 1, old
        derived = derived.replace(old, new)
    namespace = dict(
        __file__=str(Path(__file__).resolve()),
        __name__="__main__",
        observe_annual_iso=observe_annual_iso,
        observe_annual_eke=observe_annual_eke,
        configure_isoneutral_setup=configure_isoneutral_setup,
    )
    exec(compile(derived, str(source), "exec"), namespace)


if __name__ == "__main__":
    main()
