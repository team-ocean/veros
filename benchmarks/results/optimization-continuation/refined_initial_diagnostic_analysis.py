"""Inspect the two unresolved initial diagnostics using preserved paired arrays."""

from pathlib import Path
import hashlib
import json

import numpy as np

root = Path(__file__).resolve().parent
parent_path = root / "geometry-refined-initial-product-resume-gpu/result.json"
parent = json.loads(parent_path.read_text())
output = root / "refined-initial-diagnostic-analysis.json"
assert not output.exists() and parent["status"] == "measured"
settings = parent["fine_settings"]
assert settings["enable_Prandtl_tke"] and not settings["enable_idemix"]


def check(reference):
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]


def prandtl(arrays, prefix):
    n2 = arrays[prefix + "Nsqr"]
    raw_viscosity = np.minimum(settings["kappaM_max"], settings["c_k"] * arrays[prefix + "mxl"] * arrays[prefix + "sqrttke"])
    denominator = np.maximum(arrays[prefix + "K_diss_v"] / np.maximum(1e-12, raw_viscosity), 1e-12)
    observed = arrays[prefix + "Prandtlnumber"]
    errors = [float(np.max(abs(np.maximum(1.0, np.minimum(10, 6.6 * n2[..., slot] / denominator)) - observed)))
              for slot in range(n2.shape[-1])]
    assert min(errors) <= 1e-10
    return errors


check(parent["initial_jvp"])
rows = []
with np.load(parent["initial_jvp"]["path"]) as initial:
    baseline_prandtl_errors = prandtl(initial, "value_")
    radius_tangent = initial["tangent_L_rossby"]
    wet = initial["value_hfacT"] > 0
    for sample in parent["samples"]:
        check(sample["arrays"])
        with np.load(sample["arrays"]["path"]) as arrays:
            positive, negative = arrays["plus_Nsqr"], arrays["minus_Nsqr"]
            switching = np.any(((positive > 0) != (negative > 0)) & wet[..., None], axis=(-2, -1))
            difference = (arrays["plus_L_rossby"] - arrays["minus_L_rossby"]) / (2 * sample["epsilon"]) - radius_tangent
            norm2 = float(np.sum(difference**2))
            worst = np.unravel_index(np.argmax(abs(difference)), difference.shape)
            n2 = initial["value_Nsqr"][worst]
            prandtl_plus, prandtl_minus = arrays["plus_Prandtlnumber"], arrays["minus_Prandtlnumber"]
            coefficient_checks = []
            for name in ("kappaH", "K_gm", "eke_len"):
                coefficient_checks.append(dict(field=name,
                    paired_values_bitwise_equal=bool(np.array_equal(arrays["plus_" + name], arrays["minus_" + name])),
                    tangent_identically_zero=bool(np.all(initial["tangent_" + name] == 0))))
            rows.append(dict(
                epsilon=sample["epsilon"], positive_prandtl_reconstruction_errors=prandtl(arrays, "plus_"),
                negative_prandtl_reconstruction_errors=prandtl(arrays, "minus_"),
                changed_prandtl_coordinates=int(np.count_nonzero(prandtl_plus != prandtl_minus)),
                nsqr_sign_switch_columns=int(np.count_nonzero(switching)),
                radius_error_squared_fraction_in_sign_switch_columns=(float(np.sum(difference[switching]**2)) / norm2 if norm2 else 0),
                worst_radius_error_column=list(map(int, worst)),
                worst_column_minimum_positive_baseline_nsqr=float(np.min(n2[n2 > 0])) if np.any(n2 > 0) else None,
                initial_coefficient_checks=coefficient_checks,
            ))
report = dict(
    status="measured", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    baseline_prandtl_reconstruction_errors=baseline_prandtl_errors, samples=rows, new_ocean_steps=0, completed_case=False,
    scope="Reconstruct the clipped Prandtl law from saved stratification, mixing length and TKE data for each "
          "history slot, and partition Rossby-radius secant error by wet-column stratification sign changes. "
          "Check paired initial mixing coefficients separately. These diagnostics do not establish causality "
          "for the thirty-day grid-objective failure or validate its derivative.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print("Diagnostic stratification survey", [(row["epsilon"], row["nsqr_sign_switch_columns"],
      row["radius_error_squared_fraction_in_sign_switch_columns"]) for row in rows])
