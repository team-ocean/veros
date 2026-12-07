"""Native prepared conditional map at prescribed mean mixing coefficients."""
import jax.numpy as jnp
from eos5_jax_cn_carry_v1 import increments
from eos5_jax_stability_v2 import stability
from eos5_jax_event_v2 import event_moments

def prepare(high, low, mu, kh, h, d, pressure, width, bg, energy, previous, eke_rate, dt_mom, dt_tracer, gravity, rho0, ck, ce, mxl_min, mu_floor, mu_max, alpha_tke):
    coefficient = jnp.stack((kh, kh, mu, mu))
    dt = jnp.stack((dt_tracer, dt_tracer, dt_mom, dt_mom))
    cn = increments(high, low, coefficient, h, d, dt)
    stratification = stability(high, low, cn['high'], cn['low'], pressure, d, gravity, rho0)
    N = stratification['Nmid']
    difference = high[2:, 1:] - high[2:, :-1] + (low[2:, 1:] - low[2:, :-1]) + (cn['delta'][2:, 1:] - cn['delta'][2:, :-1]) / 2
    M = jnp.concatenate((jnp.sum(difference ** 2, axis=0) / d[:-1] ** 2, jnp.zeros(1, dtype=N.dtype)))
    ratio = dt_tracer / dt_mom
    source0 = M * mu_floor + eke_rate
    fraction = jnp.minimum(1, jnp.min(source0[:-1] / (ratio * bg[:-1] * N[:-1])))
    fraction = jnp.where(fraction < 1, fraction * (1 - 8 * jnp.finfo(N.dtype).eps), fraction)
    conductance = alpha_tke * 0.5 * (mu[:-1] + mu[1:]) / h[1:]
    upper = conductance / width[:-1]
    lower = conductance / width[1:]
    diagonal = jnp.zeros_like(N).at[:-1].add(-upper).at[1:].add(-lower)
    Q = jnp.diag(diagonal) + jnp.diag(upper, 1) + jnp.diag(lower, -1)
    prepared = dict(N=N, Nold=stratification['Nold'], Nnew=stratification['Nnew'], M=M, Q=Q, source0=source0, fraction=fraction, ratio=ratio)
    return (cn, prepared, (N, Q, M, bg, fraction, ratio, energy, previous, h, eke_rate, dt_mom, ck, ce, mxl_min, mu_floor, mu_max))

def conditional(high, low, mu, kh, h, d, pressure, width, bg, energy, previous, eke_rate, dt_mom, dt_tracer, gravity, rho0, ck, ce, mxl_min, mu_floor, mu_max, alpha_tke):
    cn, z, event_args = prepare(high, low, mu, kh, h, d, pressure, width, bg, energy, previous, eke_rate, dt_mom, dt_tracer, gravity, rho0, ck, ce, mxl_min, mu_floor, mu_max, alpha_tke)
    event = event_moments(*event_args)
    residual = jnp.concatenate((jnp.log(event['mean_mu'] / mu), jnp.log(event['mean_kh'][:-1] / kh[:-1])))
    return dict(cn=cn, prepared=z, event=event, residual=residual)
