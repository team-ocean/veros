"""Observe the EKE source, implicit solve and transport at seasonal failure."""

import ast
import json
from pathlib import Path

from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-seasonal-eke-observer-v1"


def observe_eke(body):
    start = next(
        i
        for i, node in enumerate(body)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "settings.enable_eke_superbee_advection"
    )
    body[start:start] = ast.parse("horizontal = vs.eke[2:-2, 2:-2, :, vs.taup1]").body
    end = next(i for i, node in enumerate(body) if isinstance(node, ast.Return))
    body[end:end] = ast.parse("""
def record_failure(_):
    owned = (slice(2, -2), slice(2, -2))
    jax.debug.callback(record, dict(
        incoming=vs.eke[owned][..., vs.tau], raw=sol, horizontal=horizontal, final=vs.eke[owned][..., vs.taup1],
        rhs=d_tri, a=a_tri, b=b_tri, c=c_tri, b_edge=b_tri_edge, water=water_mask, edge=edge_mask,
        c_int=c_int[owned], width=interior_width, nominal_width=nominal_width[owned],
        current_adv=vs.deke[owned][..., vs.tau], prior_adv=vs.deke[owned][..., vs.taum1],
        K_diss_gm=vs.K_diss_gm[owned], K_diss_h=vs.K_diss_h[owned], P_diss_skew=vs.P_diss_skew[owned],
        P_diss_hmix=vs.P_diss_hmix[owned], P_diss_iso=vs.P_diss_iso[owned]))
    return 0
jax.lax.cond(vs.itt == observed_iteration, record_failure, lambda _: 0, operand=None)
""").body


def main():
    spec = json.loads((ROOT / (PREFIX + "-specification.json")).read_text())
    checked(spec["producer"])
    observed = json.loads(checked(spec["seasonal_failure"]).read_text())
    assert (
        observed["status"] == "observed_seasonal_transfer_failure"
        and observed["steps"][-1]["failure_gate"] == "eke_positivity"
    )
    assert spec["budget"]["ordinary_steps"] == observed["ordinary_steps"] == spec["observed_step"]
    source = checked(spec["frozen_worker"])
    replacements = {
        'PREFIX = "global-adjustment-seasonal-transfer-v1"': f"PREFIX = {PREFIX!r}",
        "from global_adjustment_seasonal_forcing_v1 import": "from global_adjustment_seasonal_forcing_v3 import",
        "    from veros.core import thermodynamics, tke\n": "    from veros.core import eke, thermodynamics, tke\n",
        '            (tke, "integrate_tke_kernel", "veros/core/tke.py", donor_tke, "tke"),': '            (tke, "integrate_tke_kernel", "veros/core/tke.py", donor_tke, "tke"),\n'
        '            (eke, "integrate_eke_kernel", "veros/core/eke.py", observe_eke, "eke_split"),',
        '        assert set(captures) == {"tke", "tracer", "transport", "advection"}': """        if step == spec["observed_step"]:
            path = ROOT / PREFIX / "eke-source-stages.npz"
            with path.open("xb") as stream:
                np.savez_compressed(stream, **captures.pop("eke_split"))
            assert path.stat().st_size <= spec["budget"]["step_payload_bytes"]
            report["eke_source_stages"] = ref(path)
        assert set(captures) == {"tke", "tracer", "transport", "advection"}""",
        'jax=jax, record_transport=receive("transport"), post_solve_donor=post_solve_donor, substeps=substeps': 'jax=jax, record_transport=receive("transport"), post_solve_donor=post_solve_donor, substeps=substeps,\n'
        '        observed_iteration=spec["observed_step"] + 2',
    }
    derived = source.read_text()
    for old, new in replacements.items():
        assert derived.count(old) == 1, old
        derived = derived.replace(old, new)
    namespace = dict(__file__=str(Path(__file__).resolve()), __name__="__main__", observe_eke=observe_eke)
    exec(compile(derived, str(source), "exec"), namespace)


if __name__ == "__main__":
    main()
