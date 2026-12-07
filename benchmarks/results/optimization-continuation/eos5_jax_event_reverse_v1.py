"""Reverse derivatives of continuous, transverse prepared-column events.

The forward calculation retains its event search and interval eligibility tests.
At continuous events, internal event-time variations cancel from the endpoint
and integrated moments. Reverse differentiation therefore replays fixed internal
segment times. The final segment retains the total-time variation.

Supported only on the free-length, uncapped, interval-certified domain of the
underlying event calculation. This is a research component, not a Veros step.
"""
import jax
import jax.numpy as jnp
from eos5_jax_event_v2 import event_moments

KEYS = ('end', 'mean', 'mean_mu', 'mean_kh', 'heat')
MAX_SCALE = 16


def propagate_fixed(A, b, energy, duration):
    """Scaled Taylor propagation with static loops for reverse differentiation."""
    eye = jnp.eye(energy.shape[0], dtype=A.dtype)
    norm = jnp.max(jnp.sum(jnp.abs(A), axis=1)) * jnp.abs(duration)
    scale = jnp.maximum(0, jnp.ceil(jnp.log2(jnp.maximum(norm / .25, 1))).astype(jnp.int32))
    step = duration / jnp.exp2(scale.astype(A.dtype))
    X = A * step

    def term(k, state):
        previous, P, C, D = state
        current = previous @ X / k
        return current, P + current, C + current / (k + 1), D + current / ((k + 1) * (k + 2))

    _, P, C, D = jax.lax.fori_loop(1, 40, term, (eye, eye, eye, eye / 2))
    C, D = C * step, D * step * step

    def double(k, state):
        def active(values):
            P, C, D = values
            return P @ P, C + P @ C, 2 * D + C @ C
        return jax.lax.cond(k < scale, active, lambda values: values, state)

    P, C, D = jax.lax.fori_loop(0, MAX_SCALE, double, (P, C, D))
    end, integral = P @ energy + C @ b, C @ energy + D @ b
    return jnp.where(scale <= MAX_SCALE, end, jnp.nan), jnp.where(scale <= MAX_SCALE, integral, jnp.nan)


def replay(args, durations, count, probes):
    """Smooth replay with fixed internal event times and branch identities."""
    N, Q, M, bg, fraction, ratio, initial, previous, h, eke_rate, total, ck, ce, mxl_min, mu_floor, mu_max = args
    a = ck * jnp.sqrt(2 / N)
    gamma = ce * jnp.sqrt(N / 2)
    epsilon = jnp.asarray(1e-12, dtype=N.dtype)

    def body(i, state):
        def active(state):
            energy, moments, elapsed = state
            duration = jnp.where(i == count - 1, total - elapsed, durations[i])
            raw = a * probes[i]
            Ri = N / jnp.maximum(previous / jnp.maximum(epsilon, raw), epsilon)
            Pr = jnp.clip(6.6 * Ri, 1, 10)
            middle = (Pr > 1) & (Pr < 10) & (raw > epsilon) & (previous / jnp.maximum(epsilon, raw) > epsilon)
            ts = jnp.where(middle, 0, a / Pr)
            tc = jnp.where(middle, previous / (6.6 * N), 0)
            below = ts * probes[i] + tc < bg
            ks = jnp.where(below, (1 - fraction) * ts, ts).at[-1].set(0)
            kc = jnp.where(below, fraction * bg + (1 - fraction) * tc, tc).at[-1].set(0)
            ms = jnp.where(raw > mu_floor, a, 0)
            mc = jnp.where(raw > mu_floor, 0, mu_floor)
            A = Q + jnp.diag(M * ms - ratio * N * ks - gamma)
            b = M * mc + eke_rate - ratio * N * kc
            end, integral = propagate_fixed(A, b, energy, duration)
            moments = moments + jnp.stack((integral, ms * integral + mc * duration, ks * integral + kc * duration, gamma * integral))
            return end, moments, elapsed + duration
        return jax.lax.cond(i < count, active, lambda state: state, state)

    end, moments, _ = jax.lax.fori_loop(0, durations.shape[0], body, (initial, jnp.zeros((4, N.shape[0]), dtype=N.dtype), jnp.zeros((), dtype=N.dtype)))
    return (end, *(moments[i] / total for i in range(4)))


def capture(args):
    values = event_moments(*args)
    outputs = tuple(jnp.where(values['status'] == 0, values[key], jnp.nan) for key in KEYS)
    probes = jax.lax.stop_gradient((values['energy_path'][:-1] + values['energy_path'][1:]) / 2)
    return outputs, (args, jax.lax.stop_gradient(values['segment_dt']), values['segment_count'], probes, values['status'])


@jax.custom_vjp
def event_moment_values(*args):
    """Return five moment fields with a continuous-event reverse derivative."""
    return capture(args)[0]


def backward(residual, cotangent):
    args, durations, count, probes, status = residual
    _, pullback = jax.vjp(lambda values: replay(values, durations, count, probes), args)
    gradient = pullback(cotangent)[0]
    return tuple(jnp.where(status == 0, value, jnp.nan) for value in gradient)


event_moment_values.defvjp(lambda *args: capture(args), backward)
