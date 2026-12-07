"""Test the existing EKE-linked isoneutral coefficient on the matched failure."""

import ast
import json
from pathlib import Path

from global_adjustment_seasonal_eke_observer_v1 import observe_eke
from global_adjustment_seasonal_iso_observer_v1 import observe_isoneutral
from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-seasonal-iso-linked-v1"


def couple_diffusivity(body):
    start = next(
        i
        for i, node in enumerate(body)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "settings.enable_eke and settings.enable_eke_isopycnal_diffusion"
    )
    assert "vs.K_iso = update(vs.K_iso, at[...], vs.K_gm)" in ast.unparse(body[start])
    body[start + 1 : start + 1] = ast.parse(
        "vs.K_iso = npx.where(vs.itt >= observed_iteration, vs.K_gm, vs.K_iso)"
    ).body


def main():
    spec = json.loads((ROOT / (PREFIX + "-specification.json")).read_text())
    checked(spec["producer"])
    checked(spec["funding_evidence"])
    checked(spec["eke_observer_producer"])
    checked(spec["iso_observer_producer"])
    source = checked(spec["frozen_worker"])
    replacements = {
        'PREFIX = "global-adjustment-seasonal-transfer-v1"': f"PREFIX = {PREFIX!r}",
        "from global_adjustment_seasonal_forcing_v1 import": "from global_adjustment_seasonal_forcing_v3 import",
        "    from veros.core import thermodynamics, tke\n": "    from veros.core import eke, thermodynamics, tke\n"
        "    from veros.core.isoneutral import diffusion as neutral\n",
        '            (tke, "integrate_tke_kernel", "veros/core/tke.py", donor_tke, "tke"),': '            (tke, "integrate_tke_kernel", "veros/core/tke.py", donor_tke, "tke"),\n'
        '            (eke, "integrate_eke_kernel", "veros/core/eke.py", observe_eke, "eke_split"),\n'
        '            (eke, "set_eke_diffusivities_kernel", "veros/core/eke.py", couple_diffusivity, "unused_coupling"),\n'
        '            (neutral, "isoneutral_diffusion_kernel", "veros/core/isoneutral/diffusion.py", observe_isoneutral, "unused_iso"),',
        '        assert set(captures) == {"tke", "tracer", "transport", "advection"}': """        if step == spec["observed_step"]:
            report["matched_source_stages"] = {}
            for name in ("iso_temp", "iso_salt", "eke_split"):
                path = ROOT / PREFIX / (name + ".npz")
                with path.open("xb") as stream:
                    np.savez_compressed(stream, **captures.pop(name))
                assert path.stat().st_size <= spec["budget"]["step_payload_bytes"]
                report["matched_source_stages"][name] = ref(path)
        assert set(captures) == {"tke", "tracer", "transport", "advection"}""",
        'jax=jax, record_transport=receive("transport"), post_solve_donor=post_solve_donor, substeps=substeps': 'jax=jax, record_transport=receive("transport"), post_solve_donor=post_solve_donor, substeps=substeps,\n'
        '        observed_iteration=spec["observed_step"] + 2, record_temp=receive("iso_temp"), record_salt=receive("iso_salt"),\n'
        '        witness_index=tuple(x+2 for x in spec["witness_owned_index"][:2])',
    }
    derived = source.read_text()
    for old, new in replacements.items():
        assert derived.count(old) == 1, old
        derived = derived.replace(old, new)
    namespace = dict(
        __file__=str(Path(__file__).resolve()),
        __name__="__main__",
        observe_isoneutral=observe_isoneutral,
        observe_eke=observe_eke,
        couple_diffusivity=couple_diffusivity,
    )
    exec(compile(derived, str(source), "exec"), namespace)


if __name__ == "__main__":
    main()
