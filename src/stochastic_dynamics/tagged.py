"""Exchangeable tagged-item predictions conditioned on survival.

Given total count n and tag X, let y=X-n/N. Conditional on an upward jump,
E[y' | X,n,+]=y*(1-1/(N-n)). For a downward jump substitute n for N-n.
Thus a terminal contrast y evolves backward under a substochastic tridiagonal
operator on 1..N-1. Its off-diagonals are (N-n-1)*D and (n-1)*R and its
diagonal is the original -(N-n)*D-n*R-h. The terminal survival and mean
functions evolve under the original killed count operator. Death contributes
zero to all three functions. No approximation of within-interval changes of f.
"""

import numpy as np


def _kernel(b, T, G, A, N):
    # Each row corresponds to one unique age x gap x mortality regime.
    x = np.arange(N + 1, dtype=float)[None, :]
    f = x / N
    h = G[:, None] / 8
    a0 = np.exp(b[0] + b[1] * f)
    a1 = np.exp(b[3] + b[4] * f)
    a2 = np.exp(b[6] + b[7] * f)
    one = np.ones((len(T), N + 1))
    u = np.stack((one, one * f, one * ((x > 0) & (x < N))), axis=1)
    for i in range(7, -1, -1):
        t = T[:, None] + h * (i + 0.5)
        d = a0 * np.exp(t * b[2])
        r = a1 * np.exp(t * b[5])
        k = a2 * np.exp(t * b[8]) * (A[:, None] * 8 > i + 0.5)
        up = (N - x) * d
        down = x * r
        rate = up + down + k
        lam = np.max(rate, axis=1, keepdims=True)
        # Segment the uniformization to avoid underflow of the Poisson seed.
        splits = max(1, int(np.ceil(np.max(lam * h) / 15)))
        if splits > 4096:
            raise ArithmeticError("uniformization")
        mu = (lam * h / splits)[:, :, None]
        hold = (1.0 - rate / lam)[:, None, :]
        plus = np.stack([up, up, np.maximum(0, N - 1 - x) * d], axis=1)[:, :, :-1] / lam[:, :, None]
        minus = np.stack([down, down, np.maximum(0, x - 1) * r], axis=1)[:, :, 1:] / lam[:, :, None]
        plus[:, 2, 0] = 0.0
        minus[:, 2, -1] = 0.0
        for _ in range(splits):
            w = np.exp(-mu)
            acc = u * w
            for j in range(1, 130):
                v = hold * u
                v[:, :, :-1] += plus * u[:, :, 1:]
                v[:, :, 1:] += minus * u[:, :, :-1]
                u = v
                w *= mu / j
                acc += w * u
                if j > np.max(mu) + 1 and np.max(w) < 1.0e-17:
                    break
            else:
                raise ArithmeticError("uniformization tail")
            u = acc
    return u


def forecast(b, F, T, G, active, N):
    """Return P01 and P10. Nonexistent origin directions receive zero weight.
    If every item is initially 0 (or 1), P10 (or P01) is defined as zero for
    arithmetic only and must be excluded from the corresponding risk set.
    """
    b = np.asarray(b, float)
    assert b.shape == (9,) and np.all(np.isfinite(b)) and N >= 2
    f, t, g, a = [
        v.ravel()
        for v in np.broadcast_arrays(
            *[np.atleast_1d(np.asarray(q, float)) for q in (F, T, G, active)]
        )
    ]
    assert np.all((f >= 0) & (f <= 1) & (g > 0) & np.isfinite(t) & ((a >= 0) & (a <= 1)))
    n = np.floor(N * f + 0.5).astype(int)
    X, ix = np.unique(np.column_stack([t, g, a]), axis=0, return_inverse=True)
    Y = np.empty((len(X), 3, N + 1))
    for i in range(0, len(X), 512):
        Y[i : i + 512] = _kernel(b, *X[i : i + 512].T, N)
    surv, mean, contrast = Y[ix.ravel(), :, n].T
    f = n / N
    p = np.where(n < N, (mean - f * contrast) / surv, 0.0)
    q = np.where(n > 0, (surv - mean - (1 - f) * contrast) / surv, 0.0)
    assert np.all((p >= -1.0e-12) & (q >= -1.0e-12) & (p <= 1.0 + 1.0e-12) & (q <= 1.0 + 1.0e-12))
    return np.clip(p, 0.0, 1.0), np.clip(q, 0.0, 1.0)


def check(b, N):
    # Independent 2N-state tagged chain using the dense Padé matrix exponential.
    # No actual participant origins are used.
    from scipy.linalg import expm

    x = np.arange(N + 1)
    delta = 0.0
    mean_error = 0.0
    for T, G, A in [(50.0, 1.0, 1.0), (68.0, 3.0, 0.0), (79.0, 4.0, 1.0), (91.0, 7.0, 1.0)]:
        P = np.eye(2 * N)
        tag = np.repeat([0, 1], N)
        count = np.arange(2 * N) % N + tag
        rest = count - tag
        for i in range(8):
            t = T + G * (i + 0.5) / 8
            d, r, k = [np.exp(a + v * count / N + w * t) for a, v, w in np.array(b).reshape(3, 3)]
            Q = np.diag(-((N - count) * d + count * r + A * k))
            for j in range(2 * N):
                if rest[j] < N - 1:
                    Q[j, j + 1] = (N - 1 - rest[j]) * d[j]
                if rest[j] > 0:
                    Q[j, j - 1] = rest[j] * r[j]
                Q[j, (j + N) % (2 * N)] = r[j] if tag[j] else d[j]
            P = P @ expm(Q * (G / 8))
        P /= P.sum(axis=1, keepdims=True)
        p, q = forecast(b, x / N, T, G, A, N)
        delta = max(
            delta, np.max(abs(p[:-1] - P[:N, N:].sum(1))), np.max(abs(q[1:] - P[N:, :N].sum(1)))
        )
        expected = P @ count / N
        observed = (1 - x / N) * p + x / N * (1 - q)
        mean_error = max(mean_error, np.max(abs(observed[count] - expected)))
    assert max(delta, mean_error) < 1.0e-10
    return dict(tag_error=delta, mean_error=mean_error)


def check_count(b, N):
    """Cross-check the count likelihood kernel at four fixed synthetic origins."""
    from src.stochastic_dynamics import tipping_boundaries as tipping
    from scipy.linalg import expm

    ages = np.array(
        [[50.0, 0.125, 1], [70.0, 2.0, 1], [80.0, 4.0, 0.0], [92.0, 6.5, 1], [76.0, 4.0, 0.375]]
    )
    n = np.arange(N + 1)
    f = np.tile(n / N, len(ages))
    age, dt, on = ages.repeat(N + 1, axis=0).T
    p, q = forecast(b, f, age, dt, on, N)
    Z = tipping.predict(b, f, age, dt, on, N)
    err = np.max(abs((1 - f) * p + f * (1 - q) - Z @ (n / N)))
    X = ages.copy()
    X[:, 0] = (X[:, 0] - 70) / 10
    arr = tipping.call(tipping.standardized(b), X, None, N, predict=True)
    pe = de = 0.0
    for (ag, g, act), z in zip(ages, arr):
        P = np.eye(N + 1)
        for i in range(8):
            D, R, H = np.array(
                [
                    np.exp(x + y * n / N + t * (ag + (i + 0.5) * g / 8))
                    for x, y, t in np.asarray(b).reshape(3, 3)
                ]
            )
            up = D * (N - n)
            dn = R * n
            U = (
                np.diag(-up - dn - H * (i + 0.5 < 8 * act))
                + np.diag(up[:-1], 1)
                + np.diag(dn[1:], -1)
            )
            P = P @ expm(U * g / 8)
        den = np.exp(b[6] + b[7] * n / N + b[8] * (ag + g)) * (act == 1)
        pe = max(pe, np.max(abs(z[:, : N + 1] - P)))
        de = max(de, np.max(abs(z[:, N + 1] + P.sum(1) - 1)), np.max(abs(z[:, N + 2] - P @ den)))
    assert max(pe, de, err) < 1.0e-9
    return dict(mean_count_error=err, living_kernel_error=pe, death_kernel_error=de)
