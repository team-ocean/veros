"""Partition the remaining signed difference from the saved integrated-work replay."""

from pathlib import Path
import hashlib
import json
import traceback

import numpy as np

B = Path(__file__).resolve().parent
stem = "eos5-shared-pair-integrated-mixing-probe-v1"
sp = B / (stem + "-specification.json")
OUT = B / (stem + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(sp.read_text())
L = np.longdouble
report = dict(status="running", native_roots=0, momentum_stages=0, controls={})


def ref(path):
    path = Path(path)
    with path.open("rb") as f:
        return dict(path=str(path), sha256=hashlib.file_digest(f, "sha256").hexdigest())


def checked(entry):
    assert ref(entry["path"]) == entry, entry["path"]
    return Path(entry["path"])


def arrays(entry):
    with np.load(checked(entry), allow_pickle=False) as z:
        return dict(z)


def root(entry):
    return arrays(entry["solver_inputs"]), arrays(entry["accepted"]), arrays(entry["accepted_event"])


try:
    checked(SPEC["producer"])
    replay = json.loads(checked(SPEC["replay"]).read_text())
    assert replay["conditional_integrated_phase_work_verified"]
    with np.load(checked(SPEC["archive"]), allow_pickle=False) as z:
        area = L(z["area_t"][30, 5])
    dt, tr = L("112.5"), L("5400")
    components = (
        "stratification_J",
        "diffusivity_J",
        "whole_mixing_J",
        "friction_J",
        "eddy_J",
        "dissipation_J",
        "internal_TKE_growth_J",
    )
    for key, case in replay["cases"].items():
        host_coarse, c, trace_coarse = root(case["coarse"][0]["columns"][1])
        fine = [root(x["columns"][1]) for x in case["fine"]]
        width = host_coarse["width"].astype(L)
        weight = L(host_coarse["rho0"]) * area * width
        series = {k: [] for k in components}
        clamped = []
        for i in range(8):
            a, b = i // 2, i % 4
            fh, f, ft = fine[i // 4]
            assert np.array_equal(fh["width"], host_coarse["width"])
            nc, nf = c["N"].astype(L), f["N"].astype(L)
            khc = trace_coarse[f"phase{a}_mean_kh"].astype(L)
            khf = ft[f"phase{b}_mean_kh"].astype(L)
            diff_n = tr * np.sum(weight * (nf - nc) * (khf + khc) / 2)
            diff_k = tr * np.sum(weight * (khf - khc) * (nf + nc) / 2)
            physical = tr * np.sum(weight * (nf * khf - nc * khc))
            source_coarse = host_coarse["source_schedule"][a].astype(L) - host_coarse["eke_rate"].astype(L)
            source_fine = fh["source_schedule"][b].astype(L) - fh["eke_rate"].astype(L)
            friction = dt * np.sum(weight * (source_fine - source_coarse))
            eddy = dt * np.sum(weight * (fh["eke_rate"].astype(L) - host_coarse["eke_rate"].astype(L)))
            qh = dt * np.sum(weight * (ft[f"phase{b}_heat"].astype(L) - trace_coarse[f"phase{a}_heat"].astype(L)))
            stored_f = ft[f"phase{b}_end"].astype(L) - ft[f"phase{b}_energy_path"][0].astype(L)
            stored_c = trace_coarse[f"phase{a}_end"].astype(L) - trace_coarse[f"phase{a}_energy_path"][0].astype(L)
            growth = np.sum(weight * (stored_f - stored_c / 2))
            cp = np.clip(6.6 * nc / np.maximum(host_coarse["preceding_shear"].astype(L), L("1e-12")), 1, 10)
            fp = np.clip(6.6 * nf / np.maximum(fh["preceding_shear"].astype(L), L("1e-12")), 1, 10)
            # In each subwindow, test if switching only stored shear affects the
            # Prandtl number on its actual stratification.
            replaced = np.clip(6.6 * nf / np.maximum(host_coarse["preceding_shear"].astype(L), L("1e-12")), 1, 10)
            clamped.append(
                dict(
                    coarse_interior=int(np.count_nonzero((cp[:-1] > 1) & (cp[:-1] < 10))),
                    fine_interior=int(np.count_nonzero((fp[:-1] > 1) & (fp[:-1] < 10))),
                    shear_changes_prandtl=bool(np.any(replaced[:-1] != fp[:-1])),
                    maximum_shear_change=float(np.max(abs((replaced - fp)[:-1]))),
                )
            )
            for k, x in zip(components, (diff_n, diff_k, physical, friction, eddy, qh, growth)):
                series[k].append(x)

        sums = {k: sum(v) for k, v in series.items()}
        actual = sum(L(x["columns"][1]["mixing_work_J"]) for x in case["fine"]) - L(
            case["coarse"][0]["columns"][1]["mixing_work_J"]
        )
        assert abs(actual - sums["whole_mixing_J"]) <= L(".01")
        assert abs(sums["stratification_J"] + sums["diffusivity_J"] - sums["whole_mixing_J"]) <= L(".01")
        bank = (
            sums["friction_J"]
            + sums["eddy_J"]
            - sums["dissipation_J"]
            - sums["internal_TKE_growth_J"]
            - sums["whole_mixing_J"]
        )
        assert abs(bank) <= L(".01")
        report["controls"][key] = dict(
            totals={k: float(v) for k, v in sums.items()},
            each_subinterval={k: list(map(float, v)) for k, v in series.items()},
            source_midpoint_histories=clamped,
        )
    hi = report["controls"]["0.001"]["totals"]
    lo = report["controls"]["0.0"]["totals"]
    signed = {k: hi[k] - lo[k] for k in components}
    assert abs(signed["whole_mixing_J"] - replay["comparison"]["mixing_miss_J"]) <= 0.01
    changed = any(
        x["shear_changes_prandtl"] for b in report["controls"].values() for x in b["source_midpoint_histories"]
    )
    report.update(
        status="verified",
        integrated_error_partition_verified=True,
        signed=signed,
        preceding_shear_can_directly_change_prandtl=changed,
        scope="Algebraic partition of realized coarse versus fine trajectories. Local diffusivity, stratification and energy accounting are resolved. The partition does not hold those interacting quantities independently fixed.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(sp))
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")
print(
    json.dumps({k: report.get(k) for k in ("status", "signed", "preceding_shear_can_directly_change_prandtl", "error")})
)
if report["status"] != "verified":
    raise SystemExit(1)
