"""Independent mixed-layer forcing reconstruction for a saved seasonal carry."""

import numpy as np


def check_research_controls_are_zero(variables):
    for quantity in ("heat", "salt", "wind"):
        for mode in ("mean", "seasonal"):
            assert not np.any(np.asarray(getattr(variables, f"research_{quantity}_{mode}")))


def records(variables):
    return {
        name: np.asarray(getattr(variables, name))
        for name in ("taux", "tauy", "qnet", "qnec", "sst_clim", "sss_clim", "maskT", "dzt")
    }


def reconstruct(inputs, variables, day, rho):
    month, fraction = divmod(day % 360, 30)
    fraction /= 30

    def interpolate(name, absolute=False):
        values = np.abs(inputs[name]) if absolute else inputs[name]
        return (1 - fraction) * values[..., month] + fraction * values[..., (month + 1) % 12]

    index = int(variables.tau)
    temp = np.asarray(variables.temp)[..., -1, index]
    salt = np.asarray(variables.salt)[..., -1, index]
    surface = inputs["maskT"][..., -1]
    heat = (interpolate("qnet") + interpolate("qnec") * (interpolate("sst_clim") - temp)) * surface
    temperature = heat / (3991.86795711963 * rho)
    restore = inputs["dzt"][-1] / (30 * 86400)
    salinity = (interpolate("sss_clim") - salt) * surface * restore
    salt_roundoff = 8 * np.finfo(float).eps * restore * (interpolate("sss_clim", absolute=True) + np.abs(salt))
    ice = (temp * surface < -1.8) & (temperature < 0)
    taux, tauy = interpolate("taux"), interpolate("tauy")
    x = 0.5 * (taux[2:-2, 2:-2] + taux[1:-3, 2:-2])
    y = 0.5 * (tauy[2:-2, 2:-2] + tauy[2:-2, 1:-3])
    return dict(
        flux_T=np.where(ice, 0, temperature)[2:-2, 2:-2],
        flux_S=np.where(ice, 0, salinity)[2:-2, 2:-2],
        salt_roundoff=salt_roundoff[2:-2, 2:-2],
        forc_tke_surface=(np.sqrt((x / rho) ** 2 + (y / rho) ** 2)) ** 1.5,
        wind_x=taux[2:-2, 2:-2],
        wind_y=tauy[2:-2, 2:-2],
        ice=ice[2:-2, 2:-2],
    )


def verify(expected, tracer, tke, variables, wet, area, rho):
    actual = dict(
        flux_T=tracer["flux_T"],
        flux_S=tracer["flux_S"],
        forc_tke_surface=tke["forc_tke_surface"],
        wind_x=np.asarray(variables.surface_taux)[2:-2, 2:-2],
        wind_y=np.asarray(variables.surface_tauy)[2:-2, 2:-2],
    )
    defects = {}
    salt_difference = np.abs(actual["flux_S"] - expected["flux_S"])
    salt_limit = expected["salt_roundoff"] + 2e-13 * np.abs(expected["flux_S"]) + 1e-20
    assert np.all(salt_difference[wet] <= salt_limit[wet]), float(np.max((salt_difference / salt_limit)[wet]))
    for name in actual:
        if name != "flux_S":
            np.testing.assert_allclose(actual[name][wet], expected[name][wet], rtol=2e-13, atol=1e-20, err_msg=name)
        defects[name] = float(np.max(np.abs(actual[name][wet] - expected[name][wet])))
    return dict(
        maximum_field_errors=defects,
        maximum_salinity_error_over_roundoff_limit=float(np.max((salt_difference / salt_limit)[wet])),
        ice_mask_wet_cells=int(np.count_nonzero(expected["ice"] & wet)),
        wind_input_w=float(np.sum((area * rho * expected["forc_tke_surface"])[wet], dtype=np.longdouble)),
        heat_input_w=float(np.sum((area * rho * 3991.86795711963 * expected["flux_T"])[wet], dtype=np.longdouble)),
    )
