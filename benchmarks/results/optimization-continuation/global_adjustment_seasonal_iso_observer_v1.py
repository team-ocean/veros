"""Capture the matched isoneutral tracer update at the seasonal EKE failure."""

import ast
import json
from pathlib import Path

from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-seasonal-iso-observer-v1"


def observe_isoneutral(body):
    start = next(
        i
        for i, node in enumerate(body)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "isoneutral_diffusion_tracer"
    )
    body[start:start] = ast.parse("input_tracer = tr").body
    end = next(i for i, node in enumerate(body) if isinstance(node, ast.Return))
    body[end:end] = ast.parse("""
if iso:
    def record_failure(_):
        owned = (slice(2, -2), slice(2, -2))
        i, j = witness_index
        patch = (slice(i - 1, i + 2), slice(j - 1, j + 2))
        jax.debug.callback(record_temp if istemp else record_salt, dict(
            old=input_tracer[..., vs.tau], pre=input_tracer[owned][..., vs.taup1], post=tr[owned][..., vs.taup1],
            x=flux_east[1:-2, 2:-2], y=flux_north[2:-2, 1:-2], z=flux_top[owned],
            derivative=int_drhodX, diagnosed=vs.P_diss_iso[owned], K33=vs.K_33[owned],
            kbot=vs.kbot[owned], area=vs.area_t[owned], wet=vs.maskT, hfacT=vs.hfacT[owned],
            dzt=vs.dzt, dzw=vs.dzw, zt=vs.zt, dxt=vs.dxt, dyt=vs.dyt, dxu=vs.dxu, dyu=vs.dyu,
            cost=vs.cost, cosu=vs.cosu, local_K=vs.K_iso[patch], local_K11=vs.K_11[patch], local_K22=vs.K_22[patch],
            local_Ax=vs.Ai_ez[patch], local_Ay=vs.Ai_nz[patch], local_Zx=vs.Ai_bx[patch], local_Zy=vs.Ai_by[patch],
            local_U=vs.hfacU[patch], local_V=vs.hfacV[patch]))
        return 0
    jax.lax.cond(vs.itt == observed_iteration, record_failure, lambda _: 0, operand=None)
""").body


def main():
    spec = json.loads((ROOT / (PREFIX + "-specification.json")).read_text())
    checked(spec["producer"])
    observed = json.loads(checked(spec["seasonal_failure"]).read_text())
    source_balance = json.loads(checked(spec["eke_balance"]).read_text())
    assert (
        observed["status"] == "observed_seasonal_transfer_failure"
        and observed["steps"][-1]["failure_gate"] == "eke_positivity"
    )
    assert spec["budget"]["ordinary_steps"] == observed["ordinary_steps"] == source_balance["observed_step"]
    source = checked(spec["frozen_worker"])
    replacements = {
        'PREFIX = "global-adjustment-seasonal-transfer-v1"': f"PREFIX = {PREFIX!r}",
        "from global_adjustment_seasonal_forcing_v1 import": "from global_adjustment_seasonal_forcing_v3 import",
        "    from veros.core import thermodynamics, tke\n": "    from veros.core import thermodynamics, tke\n"
        "    from veros.core.isoneutral import diffusion as neutral\n",
        '            (tke, "integrate_tke_kernel", "veros/core/tke.py", donor_tke, "tke"),': '            (tke, "integrate_tke_kernel", "veros/core/tke.py", donor_tke, "tke"),\n'
        '            (neutral, "isoneutral_diffusion_kernel", "veros/core/isoneutral/diffusion.py", observe_isoneutral, "unused_iso"),',
        '        assert set(captures) == {"tke", "tracer", "transport", "advection"}': """        if step == spec["observed_step"]:
            report["isoneutral_stages"] = {}
            for name in ("iso_temp", "iso_salt"):
                path = ROOT / PREFIX / (name + ".npz")
                with path.open("xb") as stream:
                    np.savez_compressed(stream, **captures.pop(name))
                assert path.stat().st_size <= spec["budget"]["step_payload_bytes"]
                report["isoneutral_stages"][name] = ref(path)
        assert set(captures) == {"tke", "tracer", "transport", "advection"}""",
        'jax=jax, record_transport=receive("transport"), post_solve_donor=post_solve_donor, substeps=substeps': 'jax=jax, record_transport=receive("transport"), post_solve_donor=post_solve_donor, substeps=substeps,\n'
        '        observed_iteration=spec["observed_step"] + 2, record_temp=receive("iso_temp"), record_salt=receive("iso_salt"),\n'
        '        witness_index=tuple(x+2 for x in spec["witness_owned_index"][:2])',
    }
    derived = source.read_text()
    for old, new in replacements.items():
        assert derived.count(old) == 1, old
        derived = derived.replace(old, new)
    namespace = dict(__file__=str(Path(__file__).resolve()), __name__="__main__", observe_isoneutral=observe_isoneutral)
    exec(compile(derived, str(source), "exec"), namespace)


if __name__ == "__main__":
    main()
