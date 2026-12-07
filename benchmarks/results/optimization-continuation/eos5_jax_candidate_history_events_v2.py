"""Separate physical-viscosity-history candidate on certified free-length events."""
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.prepared_column_events import _propagate

def _coefficients(probe, N, previous, bg, fraction, a, mu_floor):
    """Return affine viscosity/thermal slopes and constants, and Prandtl number."""
    epsilon = jnp.asarray(1e-12, dtype=N.dtype)
    raw = a * probe
    Ri = N / jnp.maximum(previous / jnp.maximum(mu_floor, raw), epsilon)
    Pr = jnp.clip(6.6 * Ri, 1, 10)
    intermediate = (Pr > 1) & (Pr < 10) & (raw > mu_floor) & (previous / jnp.maximum(mu_floor, raw) > epsilon)
    ts = jnp.where(intermediate, 0, a / Pr)
    tc = jnp.where(intermediate, previous / (6.6 * N), 0)
    below = ts * probe + tc < bg
    ks = jnp.where(below, (1 - fraction) * ts, ts)
    kc = jnp.where(below, fraction * bg + (1 - fraction) * tc, tc)
    ks = ks.at[-1].set(0)
    kc = kc.at[-1].set(0)
    active = raw > mu_floor
    return (jnp.where(active, a, 0), jnp.where(active, 0, mu_floor), ks, kc, Pr)

def integrate(N, Q, M, bg, fraction, ratio, energy, previous, h, eke_rate, total, ck, ce, mxl_min, mu_floor, mu_max):
    if not jax.config.x64_enabled or N.dtype != jnp.float64:
        raise ValueError('prepared-column events require JAX float64')
    n = N.shape[0]
    max_segments = 4 * n + 1
    dtype = N.dtype
    epsilon = jnp.asarray(1e-12, dtype=dtype)
    a = ck * jnp.sqrt(2 / N)
    gamma = ce * jnp.sqrt(N / 2)
    pmin = jnp.clip(6.6 * N / jnp.maximum(previous / mu_floor, epsilon), 1, 10)
    middle = previous / (6.6 * N)
    lower = jnp.where(pmin < 10, pmin * middle / a, jnp.inf)
    upper = jnp.where(pmin < 10, 10 * middle / a, jnp.inf)
    heatcross = jnp.where(pmin < 10, jnp.where(bg <= middle, pmin, 10) * bg / a, 10 * bg / a)
    heatcross = heatcross.at[-1].set(jnp.inf)
    bounds = jnp.stack((mu_floor / a, lower, upper, heatcross), axis=1)
    pending = jnp.isfinite(bounds) & (bounds < energy[:, None])
    eligible = jnp.all(energy > 0) & jnp.all(previous >= 0) & jnp.all(6.6 * N / epsilon >= 10) & (jnp.max(jnp.sqrt(2 * energy / N)) < jnp.min(h)) & (jnp.max(a * energy) < mu_max) & jnp.all(N > 0) & jnp.all(M >= 0) & jnp.all(bg >= 0) & jnp.all(eke_rate >= 0) & jnp.all(h > 0) & (fraction >= 0) & (fraction <= 1) & (ratio > 0) & (total > 0) & (ck > 0) & (ce > 0) & (mxl_min > 0) & (mu_floor > 0) & (mu_max > mu_floor)
    status = jnp.where(eligible, 0, 1).astype(jnp.int32)
    means = jnp.zeros((4, n), dtype=dtype)
    times = jnp.zeros(max_segments + 1, dtype=dtype)
    path = jnp.zeros((max_segments + 1, n), dtype=dtype).at[0].set(energy)
    events = jnp.zeros((max_segments, n), dtype=dtype)
    durations = jnp.zeros(max_segments, dtype=dtype)
    prandtl_trace = jnp.zeros((max_segments, n), dtype=dtype)

    def condition(c):
        return (c[0] < max_segments) & ~c[6] & (c[5] == 0)

    def body(c):
        i, elapsed, E, means, pending, status, finished, times, path, events, durations, prandtl_trace, all_decreasing = c
        low = jnp.max(jnp.where(pending, bounds, 0), axis=1)
        high = jnp.min(jnp.where(~pending, bounds, jnp.inf), axis=1)
        probe = jnp.where(jnp.isfinite(high), (low + high) / 2, jnp.maximum(2 * low, E))
        ms, mc, ks, kc, Pr = _coefficients(probe, N, previous, bg, fraction, a, mu_floor)
        A = Q + jnp.diag(M * ms - ratio * N * ks - gamma)
        b = M * mc + eke_rate - ratio * N * kc
        monotone = jnp.all(A @ E + b <= 0)
        remaining = total - elapsed
        end, integral, series_ok = _propagate(A, b, E, remaining)

        def gap(point):
            safe = jnp.where(jnp.isfinite(bounds), bounds, 1)
            return jnp.min(jnp.where(pending, (point[:, None] - safe) / safe, jnp.inf))
        crossing = jnp.any(pending) & (gap(end) < 0)

        def locate(_):

            def bisect_condition(q):
                lo, hi, k, good = q
                mid = (lo + hi) / 2
                return (k < 80) & (mid != lo) & (mid != hi)

            def bisect_body(q):
                lo, hi, k, good = q
                mid = (lo + hi) / 2
                point, unused, ok = _propagate(A, b, E, mid)
                left = gap(point) >= 0
                return (jnp.where(left, mid, lo), jnp.where(left, hi, mid), k + 1, good & ok)
            lo, hi, k, good = jax.lax.while_loop(bisect_condition, bisect_body, (jnp.zeros((), dtype=dtype), remaining, jnp.int32(0), jnp.bool_(True)))
            duration = (lo + hi) / 2
            new, integ, ok = _propagate(A, b, E, duration)
            return (duration, new, integ, good & ok)
        duration, end, integral, event_ok = jax.lax.cond(crossing, locate, lambda _: (remaining, end, integral, jnp.bool_(True)), operand=None)
        unused, C, bound_ok = _propagate(A, jnp.zeros_like(A), jnp.eye(n, dtype=dtype), duration)
        eps = 500 * jnp.finfo(dtype).eps
        Cbound = jnp.abs(C) + eps * jnp.max(jnp.abs(C))
        d = A @ E + b
        derr = eps * (jnp.abs(A) @ jnp.abs(E) + jnp.abs(b))
        dl = d - derr
        du = d + derr
        lower_state = E + Cbound @ jnp.minimum(dl, 0) - eps * jnp.abs(E)
        upper_state = E + Cbound @ jnp.maximum(du, 0) + eps * jnp.abs(E)
        ad = A @ d
        aderr = jnp.abs(A) @ derr + eps * (jnp.abs(A) @ jnp.abs(d))
        lower_derivative = dl + Cbound @ jnp.minimum(ad - aderr, 0)
        upper_derivative = du + Cbound @ jnp.maximum(ad + aderr, 0)
        no_upward = (upper_state < high) | (upper_derivative <= 0)
        lower_resolved = (low == 0) | (lower_state > low) | (upper_derivative < 0) | (lower_derivative >= 0)
        domain = (lower_state > N * mxl_min ** 2 / 2) & (upper_state < N * jnp.min(h) ** 2 / 2) & (a * upper_state < mu_max)
        positive_semigroup = jnp.all(A - jnp.diag(jnp.diag(A)) >= 0)
        branch_ok = positive_semigroup & jnp.all(no_upward & lower_resolved & domain)
        remove = pending & (end[:, None] <= bounds * (1 + 128 * jnp.finfo(dtype).eps))
        new_pending = jnp.where(crossing, pending & ~remove, pending)
        event = jnp.min(jnp.where(remove, bounds, jnp.inf), axis=1)
        event = jnp.where(crossing & jnp.isfinite(event), event, 0)
        progress = ~crossing | jnp.any(remove)
        status = jnp.where(~branch_ok, 2, jnp.where(~(series_ok & event_ok & bound_ok), 3, jnp.where(jnp.any(end < 0), 4, jnp.where(~progress, 5, status))))
        means = means + jnp.stack((integral, ms * integral + mc * duration, ks * integral + kc * duration, gamma * integral))
        elapsed = elapsed + duration
        times = times.at[i + 1].set(elapsed)
        path = path.at[i + 1].set(end)
        events = events.at[i].set(event)
        durations = durations.at[i].set(duration)
        prandtl_trace = prandtl_trace.at[i].set(Pr)
        return (i + 1, elapsed, end, means, new_pending, status, ~crossing, times, path, events, durations, prandtl_trace, all_decreasing & monotone)
    c = jax.lax.while_loop(condition, body, (jnp.int32(0), jnp.zeros((), dtype=dtype), energy, means, pending, status, jnp.bool_(False), times, path, events, durations, prandtl_trace, jnp.bool_(True)))
    count, elapsed, end, means, pending, status, finished, times, path, events, durations, prandtl_trace, all_decreasing = c
    status = jnp.where((status == 0) & ~finished, 6, status)
    status = jnp.where((status == 0) & ~jnp.all(jnp.sqrt(2 * end / N) > mxl_min), 7, status)
    minimum = jnp.min(jnp.where(jnp.arange(max_segments + 1)[:, None] <= count, path, jnp.inf))
    return dict(end=end, mean=means[0] / total, mean_mu=means[1] / total, mean_kh=means[2] / total, heat=means[3] / total, segment_count=count, segment_dt=durations, segment_event_threshold=events, segment_Pr=prandtl_trace, energy_path=path, times=times, status=status, continuous_branch_certified=status == 0, monotonicity_certified=(status == 0) & all_decreasing, stage_minimum=minimum)

from benchmarks.ad_demos.prepared_column_events import _propagate_fixed, MOMENT_FIELDS

def _replay(args, durations, count, probes):
    """Smooth replay with fixed internal event times and branch identities."""
    N, Q, M, bg, fraction, ratio, initial, previous, h, eke_rate, total, ck, ce, mxl_min, mu_floor, mu_max = args
    a = ck * jnp.sqrt(2 / N)
    gamma = ce * jnp.sqrt(N / 2)

    def body(i, state):

        def active(state):
            energy, moments, elapsed = state
            duration = jnp.where(i == count - 1, total - elapsed, durations[i])
            ms, mc, ks, kc, Pr = _coefficients(probes[i], N, previous, bg, fraction, a, mu_floor)
            A = Q + jnp.diag(M * ms - ratio * N * ks - gamma)
            b = M * mc + eke_rate - ratio * N * kc
            end, integral = _propagate_fixed(A, b, energy, duration)
            moments = moments + jnp.stack((integral, ms * integral + mc * duration, ks * integral + kc * duration, gamma * integral))
            return (end, moments, elapsed + duration)
        return jax.lax.cond(i < count, active, lambda state: state, state)
    end, moments, _ = jax.lax.fori_loop(0, durations.shape[0], body, (initial, jnp.zeros((4, N.shape[0]), dtype=N.dtype), jnp.zeros((), dtype=N.dtype)))
    return (end, *(moments[i] / total for i in range(4)))

def _capture(args):
    values = integrate(*args)
    outputs = tuple((jnp.where(values['status'] == 0, values[key], jnp.nan) for key in MOMENT_FIELDS))
    probes = jax.lax.stop_gradient((values['energy_path'][:-1] + values['energy_path'][1:]) / 2)
    return (outputs, (args, jax.lax.stop_gradient(values['segment_dt']), values['segment_count'], probes, values['status']))

@jax.custom_vjp
def differentiable_moments(*args):
    """Return five moment fields with a continuous-event reverse derivative."""
    return _capture(args)[0]

def _backward(residual, cotangent):
    args, durations, count, probes, status = residual
    _, pullback = jax.vjp(lambda values: _replay(values, durations, count, probes), args)
    gradient = pullback(cotangent)[0]
    return tuple((jnp.where(status == 0, value, jnp.nan) for value in gradient))

differentiable_moments.defvjp(lambda *args: _capture(args), _backward)
