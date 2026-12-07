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
    heat_capacity = 3991.86795711963 * rho
    temperature = heat / heat_capacity
    restore = inputs["dzt"][-1] / (30 * 86400)
    salinity = (interpolate("sss_clim") - salt) * surface * restore
    ice = (temp * surface < -1.8) & (temperature < 0)
    taux, tauy = interpolate("taux"), interpolate("tauy")
    owned = (slice(2, -2), slice(2, -2))

    def center(x, y):
        return 0.5 * (x[owned] + x[1:-3, 2:-2]), 0.5 * (y[owned] + y[2:-2, 1:-3])

    x, y = center(taux, tauy)
    scale_x, scale_y = interpolate("taux", absolute=True), interpolate("tauy", absolute=True)
    abs_x, abs_y = center(scale_x, scale_y)
    heat_scale = interpolate("qnet", absolute=True) + interpolate("qnec", absolute=True) * (
        interpolate("sst_clim", absolute=True) + np.abs(temp)
    )
    salt_scale = interpolate("sss_clim", absolute=True) + np.abs(salt)
    # Bound roundoff using the magnitudes before any cancellation. The wind-to-TKE
    # conversion uses an upper bound on the centered stress magnitude.
    error_scale = dict(
        flux_T=heat_scale[owned] / heat_capacity,
        flux_S=salt_scale[owned] * restore,
        forc_tke_surface=(np.sqrt((abs_x / rho) ** 2 + (abs_y / rho) ** 2)) ** 1.5,
        wind_x=scale_x[owned],
        wind_y=scale_y[owned],
    )
    roundoff = {name: 32 * np.finfo(float).eps * values for name, values in error_scale.items()}
    return dict(
        flux_T=np.where(ice, 0, temperature)[2:-2, 2:-2],
        flux_S=np.where(ice, 0, salinity)[2:-2, 2:-2],
        roundoff=roundoff,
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
    defects, ratios = {}, {}
    for name in actual:
        difference = np.abs(actual[name][wet] - expected[name][wet])
        limit = expected["roundoff"][name][wet] + 2e-13 * np.abs(expected[name][wet]) + 1e-20
        defects[name] = float(np.max(difference))
        ratios[name] = float(np.max(difference / limit))
        assert ratios[name] <= 1, (name, ratios[name], defects[name])
    return dict(
        maximum_field_errors=defects,
        maximum_error_over_roundoff_limit=ratios,
        ice_mask_wet_cells=int(np.count_nonzero(expected["ice"] & wet)),
        wind_input_w=float(np.sum((area * rho * expected["forc_tke_surface"])[wet], dtype=np.longdouble)),
        heat_input_w=float(np.sum((area * rho * 3991.86795711963 * expected["flux_T"])[wet], dtype=np.longdouble)),
    )
