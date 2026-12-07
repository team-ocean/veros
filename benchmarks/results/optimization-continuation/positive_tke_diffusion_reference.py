"""Independent conservative reference for diffusion of positive updated TKE."""

import numpy as np


def solve(diffusion, rates, rhs):
    """Solve E + (L + R) max(E, 0) = rhs, with a surface correction.

    ``diffusion`` is I + L, with nonpositive off-diagonals and volume-weighted
    conservative L. The positive part solves a linear complementarity problem.
    Starting with positive RHS cells, each policy update only adds active cells.
    Negative stored values remain local; they do not enter the diffusive flux.
    """
    operator = diffusion + np.diag(rates)
    active = rhs > 0
    for iteration in range(len(rhs)+1):
        positive = np.zeros_like(rhs)
        if np.any(active):
            positive[active] = np.linalg.solve(operator[np.ix_(active,active)],rhs[active])
        raw = rhs-(operator-np.eye(len(rhs)))@positive
        updated = active | (raw > 0)
        if np.array_equal(updated,active):
            break
        active = updated
    else:
        raise RuntimeError("Positive-TKE diffusion policy did not converge")
    # On active cells the solve gives E directly, avoiding a residual subtraction.
    energy = np.where(active,positive,raw)
    surface_active = energy[-1] < 0
    correction = -energy[-1] if surface_active else 0.
    if surface_active:
        energy[-1] = 0.
    return energy,correction,dict(positive=positive,active=active,iterations=iteration+1,
                                 surface_active=surface_active,operator=operator)


def tangent(diffusion,rates,rhs,ddiffusion,drates,drhs):
    energy,correction,info = solve(diffusion,rates,rhs)
    active,positive,operator = info["active"],info["positive"],info["operator"]
    doperator = ddiffusion+np.diag(drates)
    dpositive = np.zeros_like(rhs)
    if np.any(active):
        dpositive[active] = np.linalg.solve(operator[np.ix_(active,active)],(drhs-doperator@positive)[active])
    draw = drhs-doperator@positive-(operator-np.eye(len(rhs)))@dpositive
    derivative = np.where(active,dpositive,draw)
    dcorrection = -derivative[-1] if info["surface_active"] else 0.
    if info["surface_active"]:
        derivative[-1] = 0.
    return energy,correction,derivative,dcorrection,info
