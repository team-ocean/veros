"""Verify the surface-bounded seasonal work budgets and annual residual."""

import json
import time
from pathlib import Path

from global_adjustment_linked_annual_check_v1 import annual_residual, observation_comparison, source_checks
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-surface-work-annual-check-v1"


def load(item):
    return json.loads(checked(item).read_text())


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    run = load(spec["seasonal_run"])
    options = load(run["specification"])
    preparation = load(options["preparation"])
    original = load(options["baseline_annual"])
    finite = load(spec["prior_finite_balance"])
    criteria = load(finite["specification"])
    assert options["activation_step"] == 1 and run["ordinary_steps"] == len(run["steps"])
    assert run["status"] in {"completed_seasonal_transfer", "observed_seasonal_transfer_failure"}
    observations = observation_comparison(run, load(options["seasonal_archive"]), original)
    for row in observations:
        row["difference_from_surface_uncapped"] = row.pop("difference_from_projected_fixed_diffusivity")
    sample = source_checks(run, preparation, options, criteria)
    minimum_debit_headroom = float("inf")
    maximum_relative_signed_power_defect = 0.0
    debit_steps = credit_steps = 0
    for step in run["steps"]:
        work = step["work_budget"]
        power = work["global_signed_power_w"]
        assert work["surface_debit_bound_active"] == (power > 0)
        debit_steps += power > 0
        credit_steps += power < 0
        if power > 0:
            minimum_debit_headroom = min(minimum_debit_headroom, work["incoming_capacity_over_requested_power"])
        if power:
            maximum_relative_signed_power_defect = max(
                maximum_relative_signed_power_defect, abs(work["global_power_defect_w"] / power)
            )
    residual = None
    if "annual_endpoint" in run:
        assert run["ordinary_steps"] == 360
        residual = annual_residual(run, options, preparation)
    witness = load(options["verified_match"])
    result = dict(
        status="verified_surface_bounded_seasonal_run",
        rollout_status=run["status"],
        verified_native_steps=run["ordinary_steps"],
        matched_solution_step=witness["step"],
        annual_residual=residual,
        original_root_residual_threshold=options["original_root_residual_threshold"],
        positive_debit_steps=debit_steps,
        negative_credit_steps=credit_steps,
        minimum_debit_capacity_over_requested_power=minimum_debit_headroom if debit_steps else None,
        maximum_relative_signed_power_defect=maximum_relative_signed_power_defect,
        monthly_observables=observations,
        sampled_source_budgets=sample,
        scope="The earlier linked-closure series uses the same restart and earlier research changes but leaves the surface debit uncapped, and stops on step 176. Legacy differences additionally reflect the other interventions and initial TKE projection.",
        host_seconds=time.monotonic() - started,
        ordinary_steps=0,
        AD_calls=0,
        specification=specification,
        producer=ref(__file__),
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
