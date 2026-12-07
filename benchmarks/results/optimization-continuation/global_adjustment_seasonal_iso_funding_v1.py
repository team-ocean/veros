"""Locate the vertical charge and measure the existing EKE-linked alternative."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-seasonal-iso-funding-v1"


def load(path):
    return json.loads(checked(path).read_text())


def main():
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    finite = load(spec["isoneutral_balance"])
    inputs = load(finite["specification"])
    observation = load(inputs["observer"])
    options = load(observation["specification"])
    preparation = load(options["preparation"])
    settings = preparation["model_settings"]
    position = tuple(finite["witness"]["owned_index"])
    assert settings["enable_eke"] and not settings["enable_eke_isopycnal_diffusion"]
    with ZipFile(checked(options["archived_source"])) as archive:
        name = "veros/core/eke.py"
        source = archive.read(name)
        assert hashlib.sha256(source).hexdigest() == preparation["provenance"]["source_sha256"][name]
        code = source.decode()
    assert "if settings.enable_eke and settings.enable_eke_isopycnal_diffusion:" in code
    assert "vs.K_iso = update(vs.K_iso, at[...], vs.K_gm)" in code
    stage_spec = load(spec["eke_balance"])
    stage_inputs = load(stage_spec["specification"])
    eke_observer = load(stage_inputs["observed"])
    with np.load(checked(eke_observer["eke_source_stages"]), allow_pickle=False) as eke:
        old_eke = float(eke["incoming"][position])
        c_int = float(eke["c_int"][position])
    # The archived damping and GM formula use the same mixing length and sqrt(EKE).
    coupled_K = min(settings["eke_k_max"], settings["eke_c_k"] * settings["eke_c_eps"] * old_eke / c_int)
    split = {}
    i, j, k = position
    absolute = (
        settings["dt_tracer"] * settings["grav"] / (settings["rho_0"] * finite["witness"]["occupied_cell_volume_m3"])
    )
    for key in ("iso_temp", "iso_salt"):
        with np.load(checked(observation["isoneutral_stages"][key]), allow_pickle=False) as data:
            grad = data["derivative"][i + 2, j + 2, k + 1] - data["derivative"][i + 2, j + 2, k]
            explicit_flux = data["z"][position]
            implicit_flux = (
                data["K33"][position] * (data["post"][i, j, k + 1] - data["post"][position]) / data["dzw"][k]
            )
            coefficient = absolute * data["area"][i, j] * grad
            split[key] = dict(
                explicit_cross_charge_m2_s2=float(explicit_flux * coefficient),
                implicit_diagonal_charge_m2_s2=float(implicit_flux * coefficient),
                configured_isoneutral_diffusivity_m2_s=float(data["local_K"][1, 1, k]),
                native_K33_m2_s=float(data["K33"][position]),
            )
    reconstructed = sum(v["explicit_cross_charge_m2_s2"] + v["implicit_diagonal_charge_m2_s2"] for v in split.values())
    np.testing.assert_allclose(reconstructed, finite["witness"]["native_vertical_charge_m2_s2"], rtol=2e-13, atol=1e-18)
    report = dict(
        status="verified_archived_isoneutral_source_choice",
        witness_owned_index=list(position),
        incoming_eke_m2_s2=old_eke,
        eke_linked_diffusivity_at_witness_m2_s=coupled_K,
        independent_steep_slope_floor_m2_s=settings["K_iso_steep"],
        vertical_native_charge_split=split,
        scope="The alternate coefficient is recovered from the observed damping on the matched EKE replay. The linked-computation mode has not been used to recompute the native tracer fluxes, steep-slope fallback or EKE trajectory.",
        ordinary_steps=0,
        AD_calls=0,
        specification=specification,
        producer=ref(__file__),
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
