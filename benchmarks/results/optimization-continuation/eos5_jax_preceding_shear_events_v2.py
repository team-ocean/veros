"""Research event integration with certified upward and downward crossings."""
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.prepared_column_events import _propagate

def _coefficients(probe, N, previous, bg, fraction, a, mu_floor, *, floored_history=False):
    """Return affine viscosity/thermal slopes and constants, and Prandtl number."""
    epsilon = jnp.asarray(1e-12, dtype=N.dtype)
    raw = a * probe
    Ri = N / jnp.maximum(previous, epsilon)
    Pr = jnp.clip(6.6 * Ri, 1, 10)
    ts = a / Pr
    tc = jnp.zeros_like(N)
    below = ts * probe + tc < bg
    ks = jnp.where(below, (1 - fraction) * ts, ts)
    kc = jnp.where(below, fraction * bg + (1 - fraction) * tc, tc)
    ks = ks.at[-1].set(0)
    kc = kc.at[-1].set(0)
    active = raw > mu_floor
    return (jnp.where(active, a, 0), jnp.where(active, 0, mu_floor), ks, kc, Pr)

def integrate(
    N,
    Q,
    M,
    bg,
    fraction,
    ratio,
    energy,
    previous,
    h,
    eke_rate,
    total,
    ck,
    ce,
    mxl_min,
    mu_floor,
    mu_max,
    *,
    floored_history=False,
):
    if not jax.config.x64_enabled or N.dtype != jnp.float64:
        raise ValueError("prepared-column events require JAX float64")
    n = N.shape[0]
    max_segments = 2 * n + 1
    dtype = N.dtype
    epsilon = jnp.asarray(1e-12, dtype=dtype)
    a = ck * jnp.sqrt(2 / N)
    gamma = ce * jnp.sqrt(N / 2)
    Pr = jnp.clip(6.6 * N / jnp.maximum(previous, epsilon), 1, 10)
    heatcross = (Pr * bg / a).at[-1].set(jnp.inf)
    bounds = jnp.stack((mu_floor / a, heatcross), axis=1)
    pending = jnp.isfinite(bounds) & (bounds < energy[:, None])
    eligible = (
        jnp.all(energy > 0)
        & jnp.all(previous >= 0)
        & jnp.all(6.6 * N / epsilon >= 10)
        & (jnp.max(jnp.sqrt(2 * energy / N)) < jnp.min(h))
        & (jnp.max(a * energy) < mu_max)
        & jnp.all(N > 0)
        & jnp.all(M >= 0)
        & jnp.all(bg >= 0)
        & jnp.all(eke_rate >= 0)
        & jnp.all(h > 0)
        & (fraction >= 0)
        & (fraction <= 1)
        & (ratio > 0)
        & (total > 0)
        & (ck > 0)
        & (ce > 0)
        & (mxl_min > 0)
        & (mu_floor > 0)
        & (mu_max > mu_floor)
    )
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
        (
            i,
            elapsed,
            E,
            means,
            pending,
            status,
            finished,
            times,
            path,
            events,
            durations,
            prandtl_trace,
            all_decreasing,
        ) = c
        low = jnp.max(jnp.where(pending, bounds, 0), axis=1)
        high = jnp.min(jnp.where(~pending, bounds, jnp.inf), axis=1)
        probe = jnp.where(jnp.isfinite(high), (low + high) / 2, jnp.maximum(2 * low, E))
        ms, mc, ks, kc, Pr = _coefficients(
            probe, N, previous, bg, fraction, a, mu_floor, floored_history=floored_history
        )
        A = Q + jnp.diag(M * ms - ratio * N * ks - gamma)
        b = M * mc + eke_rate - ratio * N * kc
        monotone = jnp.all(A @ E + b <= 0)
        remaining = total - elapsed
        end, integral, series_ok = _propagate(A, b, E, remaining)

        def gap(point):
            down = jnp.where(low > 0, (point - low) / jnp.where(low > 0, low, 1), jnp.inf)
            up = jnp.where(jnp.isfinite(high), (high - point) / jnp.where(jnp.isfinite(high), high, 1), jnp.inf)
            return jnp.min(jnp.minimum(down, up))

        crossing = gap(end) < 0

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

            lo, hi, k, good = jax.lax.while_loop(
                bisect_condition, bisect_body, (jnp.zeros((), dtype=dtype), remaining, jnp.int32(0), jnp.bool_(True))
            )
            duration = (lo + hi) / 2
            new, integ, ok = _propagate(A, b, E, duration)
            return (duration, new, integ, good & ok)

        duration, end, integral, event_ok = jax.lax.cond(
            crossing, locate, lambda _: (remaining, end, integral, jnp.bool_(True)), operand=None
        )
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
        upper_resolved = (upper_state < high) | (upper_derivative <= 0) | (lower_derivative > 0)
        lower_resolved = (low == 0) | (lower_state > low) | (upper_derivative < 0) | (lower_derivative >= 0)
        domain = (
            (lower_state > N * mxl_min**2 / 2) & (upper_state < N * jnp.min(h) ** 2 / 2) & (a * upper_state < mu_max)
        )
        positive_semigroup = jnp.all(A - jnp.diag(jnp.diag(A)) >= 0)
        branch_ok = positive_semigroup & jnp.all(upper_resolved & lower_resolved & domain)
        tolerance = 128 * jnp.finfo(dtype).eps
        remove = pending & (end[:, None] <= bounds * (1 + tolerance)) & (upper_derivative[:, None] < 0)
        add = ~pending & jnp.isfinite(bounds) & (end[:, None] >= bounds * (1 - tolerance)) & (lower_derivative[:, None] > 0)
        new_pending = jnp.where(crossing, (pending & ~remove) | add, pending)
        event = jnp.min(jnp.where(remove | add, bounds, jnp.inf), axis=1)
        event = jnp.where(crossing & jnp.isfinite(event), event, 0)
        progress = ~crossing | jnp.any(remove | add)
        status = jnp.where(
            ~branch_ok,
            2,
            jnp.where(
                ~(series_ok & event_ok & bound_ok), 3, jnp.where(jnp.any(end < 0), 4, jnp.where(~progress, 5, status))
            ),
        )
        means = means + jnp.stack(
            (integral, ms * integral + mc * duration, ks * integral + kc * duration, gamma * integral)
        )
        elapsed = elapsed + duration
        times = times.at[i + 1].set(elapsed)
        path = path.at[i + 1].set(end)
        events = events.at[i].set(event)
        durations = durations.at[i].set(duration)
        prandtl_trace = prandtl_trace.at[i].set(Pr)
        return (
            i + 1,
            elapsed,
            end,
            means,
            new_pending,
            status,
            ~crossing,
            times,
            path,
            events,
            durations,
            prandtl_trace,
            all_decreasing & monotone,
        )

    c = jax.lax.while_loop(
        condition,
        body,
        (
            jnp.int32(0),
            jnp.zeros((), dtype=dtype),
            energy,
            means,
            pending,
            status,
            jnp.bool_(False),
            times,
            path,
            events,
            durations,
            prandtl_trace,
            jnp.bool_(True),
        ),
    )
    (
        count,
        elapsed,
        end,
        means,
        pending,
        status,
        finished,
        times,
        path,
        events,
        durations,
        prandtl_trace,
        all_decreasing,
    ) = c
    status = jnp.where((status == 0) & ~finished, 6, status)
    status = jnp.where((status == 0) & ~jnp.all(jnp.sqrt(2 * end / N) > mxl_min), 7, status)
    minimum = jnp.min(jnp.where(jnp.arange(max_segments + 1)[:, None] <= count, path, jnp.inf))
    return dict(
        end=end,
        mean=means[0] / total,
        mean_mu=means[1] / total,
        mean_kh=means[2] / total,
        heat=means[3] / total,
        segment_count=count,
        segment_dt=durations,
        segment_event_threshold=events,
        segment_Pr=prandtl_trace,
        energy_path=path,
        times=times,
        status=status,
        continuous_branch_certified=status == 0,
        monotonicity_certified=(status == 0) & all_decreasing,
        stage_minimum=minimum,
    )
