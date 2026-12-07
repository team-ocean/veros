"""Hydrostatic gradients from vertically integrated horizontal density differences."""

from veros import veros_kernel
from veros.core.operators import numpy as npx, update, at, for_loop


@veros_kernel
def hydrostatic_gradient(rho, dzw, mask_u, mask_v, cost, dxu, dyu, grav, rho0):
    differences = npx.stack((rho[3:-1, 2:-2]-rho[2:-2, 2:-2], rho[2:-2, 3:-1]-rho[2:-2, 2:-2]), axis=-1)
    integral = npx.zeros_like(differences)
    integral = update(integral, at[..., -1, :], 0.5*differences[..., -1, :]*grav/rho0*dzw[-1])

    def integrate(k_inverse, values):
        k = rho.shape[-1]-k_inverse-1
        return update(values, at[..., k, :], values[..., k+1, :] + 0.5*dzw[k]*grav/rho0*(differences[..., k+1, :]+differences[..., k, :]))

    integral = for_loop(1, rho.shape[-1], integrate, integral)
    east = -integral[..., 0] / (cost[None, 2:-2, None]*dxu[2:-2, None, None]) * mask_u[2:-2, 2:-2]
    north = -integral[..., 1] / dyu[None, 2:-2, None] * mask_v[2:-2, 2:-2]
    return east, north
