"""Run the matched and day-one surface-work comparisons with the frozen seasonal driver."""

import json
import sys
from pathlib import Path

from global_adjustment_surface_debit_v1 import add_surface_policy, select_surface_work
from global_adjustment_surface_work_capacity_v1 import all_cell_work
from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
STAGES = {
    "matched": "global-adjustment-surface-work-native-match-v1",
    "from-start": "global-adjustment-surface-work-native-annual-v1",
}


def patch_native_worker(source):
    replacements = {
        ").body\n\n\ndef verify_work(tke_stage, advection, volume, settings):": ").body\n    add_surface_policy(body)\n\n\ndef verify_work(tke_stage, advection, volume, settings, surface_active):",
        "    if power:\n        allocated, _ = work_allocation(": "    if power > 0 and surface_active:\n"
        '        stock = np.maximum(0, tke_stage["input_tke"]) * width / nominal\n'
        "        allocated, capacity, _, _ = all_cell_work(power, stock, work_volume, dt)\n"
        "    elif power:\n        allocated, _ = work_allocation(",
        '        minimum_surface_raw_tke_m2_s2=float(tke_stage["sol"][..., -1][wet[..., -1]].min()),': '        minimum_surface_raw_tke_m2_s2=float(tke_stage["sol"][..., -1][wet[..., -1]].min()),\n'
        "        surface_debit_bound_active=bool(power > 0 and surface_active),\n"
        "        incoming_capacity_over_requested_power=capacity / power if power > 0 and surface_active else None,",
        '        row["work_budget"] = verify_work(tke_stage, advection, volume, settings)': '        row["work_budget"] = verify_work(tke_stage, advection, volume, settings, step >= spec["activation_step"])',
        '        witness_index=tuple(x+2 for x in spec["witness_owned_index"][:2]), record_eke_summary=receive("eke_summary"), energy_margin=spec["sign_margin_m2_s2"]': '        witness_index=tuple(x+2 for x in spec["witness_owned_index"][:2]), record_eke_summary=receive("eke_summary"), energy_margin=spec["sign_margin_m2_s2"],\n'
        '        select_surface_work=select_surface_work, activation_iteration=spec["activation_step"] + 2',
    }
    for old, new in replacements.items():
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    start = source.index("        final_packed = np.asarray(model.pack_final(carry, initial))")
    end = source.index("\n    write_result(output, report)", start)
    block = source[start:end]
    source = (
        source[:start]
        + '        if report["ordinary_steps"] == 360:\n'
        + "\n".join("    " + line for line in block.splitlines())
        + source[end:]
    )
    return source


def main():
    mode = sys.argv[1]
    if mode in STAGES:
        prefix = STAGES[mode]
        sys.argv.pop()
    else:
        prefix = Path(mode).name.removesuffix("-result.json")
        assert prefix in STAGES.values()
    spec = json.loads((ROOT / (prefix + "-specification.json")).read_text())
    for key in ("producer", "surface_policy_producer", "surface_oracle_producer", "failure_witness"):
        checked(spec[key])
    if prefix == STAGES["from-start"]:
        matched = json.loads(checked(spec["verified_match"]).read_text())
        assert matched["status"] == "verified_native_surface_debit_match"
    annual = checked(spec["annual_driver"]).read_text()
    replacements = {
        'PREFIX = "global-adjustment-linked-annual-v1"': f"PREFIX = {prefix!r}",
        "    namespace = dict(\n": "    derived = patch_native_worker(derived)\n    namespace = dict(\n",
        "        configure_isoneutral_setup=configure_isoneutral_setup,": "        configure_isoneutral_setup=configure_isoneutral_setup,\n        add_surface_policy=add_surface_policy, select_surface_work=select_surface_work, all_cell_work=all_cell_work,",
    }
    for old, new in replacements.items():
        assert annual.count(old) == 1, old
        annual = annual.replace(old, new)
    namespace = dict(
        __file__=str(Path(__file__).resolve()),
        __name__="__main__",
        patch_native_worker=patch_native_worker,
        select_surface_work=select_surface_work,
        add_surface_policy=add_surface_policy,
        all_cell_work=all_cell_work,
    )
    exec(compile(annual, spec["annual_driver"]["path"], "exec"), namespace)


if __name__ == "__main__":
    main()
