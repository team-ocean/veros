"""Summarize stage attribution on the common prefix of the two routing runs."""

import argparse
import hashlib
import json
from pathlib import Path

MATCHED = (
    "revision",
    "forcing_md5",
    "forcing_sha256",
    "producer_sha256",
    "record_source_sha256",
    "original_kernel_sha256",
    "native_cpu_tdma_sha256",
    "time_averaging_disabled",
    "shared_immutable_initial_fills",
    "matched_settings_sha256",
    "wet_mask_sha256",
    "jax",
    "numpy",
    "scipy",
)


def load(path):
    payload = path.read_bytes()
    return json.loads(payload), dict(
        path=path.name, sha256=hashlib.sha256(payload).hexdigest()
    )


def concise(row, kind):
    values = row[kind]
    return dict(
        step=row["step"],
        wet=values["wet"],
        stages=dict(
            zip(
                (
                    "incoming",
                    "implicit_rhs",
                    "implicit_solution",
                    "before_advection",
                    "endpoint",
                ),
                values["negatives"],
                strict=True,
            )
        ),
        final_minimum=values["final_minimum"],
        final_maximum=values["final_maximum"],
        final_negative_cells_split_by_first_stage=dict(
            zip(
                ("implicit", "later_before_advection", "advection"),
                values["final_crossings_by_stage"],
                strict=True,
            )
        ),
        argmin_owned_index=values["argmin"],
        argmin_stage_values=values["stage_values_at_final_minimum"],
        argmin_source_increments=values["sources_at_final_minimum"],
    )


def compare(off, on):
    assert off["enable_take_P_diss_adv_from_tke"] is False
    assert on["enable_take_P_diss_adv_from_tke"] is True
    assert all(off[key] == on[key] for key in MATCHED)
    common = min(len(off["steps"]), len(on["steps"]))
    assert common > 0
    result = dict(
        status="verified_paired_routing_comparison",
        revision=off["revision"],
        common_steps=common,
        common_model_hours=0.5 * common,
        same_first_step_eke_metrics=off["steps"][0]["eke"] == on["steps"][0]["eke"],
        scope="Paired routing change at fixed PR 918 head. The existing first-step native mixing terms are unchanged. Stage counts describe this sampled startup, without an isolated EKE mechanism intervention or long-run stability result.",
        initialization="Identical immutable fills share JAX CPU storage during model-state construction. Time averaging is disabled in both runs. Stock numerical kernels are unchanged apart from read-only observations.",
        lanes={},
    )
    for lane, report in (("off", off), ("on", on)):
        steps = report["steps"][:common]
        assert [row["step"] for row in steps] == list(range(1, common + 1))
        assert report["AD_calls"] == 0
        first = steps[0]["tke"]
        tke = concise(steps[0], "tke")
        for key in (
            "interior_negative_rhs",
            "interior_negative_rhs_without_vertical_conversion",
            "interior_negative_rhs_without_both_vertical_terms",
            "interior_nonzero_advection_work",
        ):
            tke[key] = first[key]
        onset = next((row for row in steps if row["eke"]["negatives"][-1]), None)
        earlier = next((row for row in steps if row["eke"]["negatives"][2]), None)
        result["lanes"][lane] = dict(
            status=report["status"],
            measured_steps=len(report["steps"]),
            resource_budget=report["resource_budget"],
            first_step_tke=tke,
            first_negative_eke_implicit=concise(earlier, "eke") if earlier else None,
            first_negative_eke_endpoint=concise(onset, "eke") if onset else None,
            last_matched_tke=concise(steps[-1], "tke"),
            last_matched_eke=concise(steps[-1], "eke"),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("off", type=Path)
    parser.add_argument("on", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    off, off_ref = load(args.off)
    on, on_ref = load(args.on)
    result = compare(off, on)
    result["inputs"] = dict(off=off_ref, on=on_ref)
    with args.destination.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
