"""Longitudinal low-symptom odds shifts, sequential regressions and exact score integration."""

import numpy as np
from scipy.linalg import solve
from scipy.linalg.blas import dsyrk
from scipy.special import expit

POL = [("Natural", 1.0)] + [(p, d) for p in ["P1", "P2", "P3"] for d in [1.10, 1.25, 1.50]]
K = len(POL)
LABELS = [(m, p, d) for m in ["AIPW", "IPW", "OR", "gformula"] for p, d in POL] + [
    ("gformula", "LMTP", None),
    ("LMTP", "Natural", 1.0),
    ("LMTP", "LMTP", None),
    ("LMTP_logit", "Natural", 1.0),
    ("LMTP_logit", "LMTP", None),
]
SUB = ["all", "independent", "limited"]


def sys_solve(G, r, lam=0.20):
    G.flat[:: G.shape[0] + 1] += lam
    G[0, 0] -= lam
    return solve(G, r, assume_a="pos", check_finite=False, lower=True)


def reg(X, y, w):
    n = X.shape[0]
    t = y.reshape(n, -1)
    return sys_solve(
        dsyrk(1.0, (X * np.sqrt(w)[:, None]).T, lower=1), X.T @ (t * w[:, None])
    ).reshape(X.shape[1], *y.shape[1:])


class Logit:
    def __init__(self, X, y):
        self.x = X
        self.y = y.astype(float)
        self.start = None
        self.worst = 0.0
        self.calls = 0
        self.maxit = 0

    def __call__(self, w, shift=None):
        X, y = self.x, self.y
        lam = 0.50
        n = w.sum()
        a = np.dot(w, y) / n
        if a <= 0 or a >= 1:
            return np.full(len(w) if shift is None else (len(w), 2), a)
        if self.start is None:
            b = np.zeros(X.shape[1])
            b[0] = np.log(a / (1.0 - a))
        else:
            b = self.start.copy()
        eta = X @ b
        for it in range(40):
            p = expit(eta)
            g = X.T @ (w * (p - y))
            g[1:] += lam * b[1:]
            dev = np.abs(g).max() / n
            if dev < 3.0e-8:
                break
            z = X * np.sqrt(w * p * (1.0 - p))[:, None]
            h = dsyrk(1.0, z.T, lower=1)
            del z
            dx = sys_solve(h, g, lam)
            v = X @ dx
            step = 1.0
            if np.max(abs(v)) > 1.5:
                base = np.dot(w, np.logaddexp(0.0, eta) - y * eta) + 0.5 * lam * (b[1:] @ b[1:])
                while step > 1.0e-6:
                    cand = b - step * dx
                    t = eta - step * v
                    if (
                        w @ (np.logaddexp(0.0, t) - y * t) + 0.5 * lam * (cand[1:] @ cand[1:])
                        <= base + 1.0e-9
                    ):
                        break
                    step *= 0.5
            b -= step * dx
            eta -= step * v
        assert dev < 1.0e-7
        if self.start is None:
            self.start = b
        self.worst = max(self.worst, float(dev))
        self.calls += 1
        self.maxit = max(self.maxit, it + 1)
        if shift is not None:
            return np.column_stack([p, expit(shift @ b)])
        return p


def quantile(x, w):
    # Integer bootstrap frequencies. Identical to percentiles on expanded windows.
    order = np.argsort(x)
    cum = w[order].cumsum()
    h = (cum[-1] - 1) * np.array([0.01, 0.99])
    frac = h % 1
    return (
        x[order[cum.searchsorted(np.floor(h), side="right")]] * (1 - frac)
        + x[order[cum.searchsorted(np.ceil(h), side="right")]] * frac
    )


def attach(s):
    s.models = [Logit(s.H, s.low)] + [Logit(s.C, obs) for obs in s.obs]
    s.delta = np.column_stack(
        [
            np.where(
                (p == "P3") | ((p == "P1") & (s.prev == 1)) | ((p == "P2") & (s.prev == 0)), d, 1.0
            )
            for p, d in POL
        ]
    )
    s.live = ~s.dead
    s.blocks = [s.wave == a for a in np.unique(s.wave)] if s.c == "share" else [np.ones(s.n, bool)]
    s.lmodels = {}
    s.pattern = np.stack([s.score / s.mx, (s.score / s.mx) ** 2], axis=1)
    s.modified = np.stack([s.changed / s.mx, (s.changed / s.mx) ** 2], axis=1)


def nuisance(s, w):
    p = s.models[0](w)
    den = 1 + (s.delta - 1) * p[:, None]
    q = s.delta * p[:, None] / den
    r = (1 + (s.delta - 1) * s.low[:, None]) / den
    phi = q + (s.low - p)[:, None] * s.delta / den**2
    assert np.max(abs(phi[:, 0] - s.low)) < 1e-12
    gs = []
    log = []
    for m, obs in zip(s.models[1:], s.obs):
        g = m(w * s.live)
        ip = np.zeros(s.n)
        for block in s.blocks:
            avail = obs & block
            al = s.live & block
            total = w[al].sum()
            if total == 0:
                continue
            num = w[avail].sum() / total
            assert num > 0
            raw = num / np.maximum(1.0e-9, g[avail])
            lo, hi = quantile(raw, w[avail])
            stab = np.clip(raw, lo, hi)
            # Calibrate each retained survivor stratum to the size at risk.
            ip[avail] = stab * (total / (stab @ w[avail]))
            log.append([num, lo, hi, ip[avail].max()])
        assert abs(ip @ w - w[s.live].sum()) < 1e-6
        gs.append(ip)
    return p, q, r, phi, np.stack(gs, axis=1), np.asarray(log)


def predict(X, b):
    return (X @ b.reshape(len(b), -1)).reshape(len(X), *b.shape[1:])


def binary(s, w, ip, q, phi, r, Y, aug):
    # Y,aug have dimensions [row, policy (1 at terminal), outcome, (limited,dead)].
    # Two-part conditional means keep confirmed deaths in the full risk set.
    if s.last:
        b = reg(s.X, Y[:, :, :, 1], w)
        b1 = predict(s.H, b[:-3])
        b0 = b1 + predict(s.mod, b[-3:])
        d0 = np.clip(b0, 0.0, 1.0)
        d1 = np.clip(b1, 0.0, 1.0)
    v0 = []
    v1 = []
    for k in range(Y.shape[2]):
        # Regression conditional on retention among those not dead at this step.
        denom = 1 - Y[:, :, k, 1]
        observed = np.divide(Y[:, :, k, 0], denom, out=np.zeros_like(denom), where=denom > 1e-9)
        if s.last:
            c = reg(s.X, observed, w * s.obs[k])
            a = predict(s.H, c[:-3])
            u = predict(s.mod, c[-3:])
            v0.append(np.clip(a + u, 0.0, 1.0) * (1 - d0[:, :, k]))
            v1.append(np.clip(a, 0.0, 1.0) * (1 - d1[:, :, k]))
        else:
            # At the first step regress the continuation directly among returners;
            # early confirmed deaths independently enter the full marginal.
            c = reg(s.X, Y[:, :, k, 0], w * s.reach)
            a = predict(s.H, c[:-3])
            u = predict(s.mod, c[-3:])
            v0.append(np.clip(a + u, 0.0, 1.0) * (1 - s.dx0))
            v1.append(np.clip(a, 0.0, 1.0) * (1 - s.dx1))
    if not s.last:
        ct = reg(s.X, Y[:, :, :, 1], w * s.reach)
        a = predict(s.H, ct[:-3])
        u = predict(s.mod, ct[-3:])
        d0 = s.dx0[:, :, None] + (1 - s.dx0[:, :, None]) * np.clip(a + u, 0.0, 1.0)
        d1 = s.dx1[:, :, None] + (1 - s.dx1[:, :, None]) * np.clip(a, 0.0, 1.0)
    v0 = np.stack(v0, axis=2)
    v1 = np.stack(v1, axis=2)
    v0 = np.minimum(v0, 1 - d0)
    v1 = np.minimum(v1, 1 - d1)
    high = np.stack([v1, d1], axis=-1)
    diff = np.stack([v0 - v1, d0 - d1], axis=-1)
    fitted = high + s.low[:, None, None, None] * diff
    Q = high + q[:, :, None, None] * diff
    # Censoring augmentation: condition on each observed immediate death flag.
    if s.last:
        fitD = fitted[:, :, :, 1]
        future = np.zeros_like(fitted)
        future[:, :, :, 0] = np.divide(
            fitted[:, :, :, 0], 1 - fitD, out=np.zeros_like(fitD), where=fitD < 1.0 - 1e-10
        )
    else:
        surv = 1.0 - s.dxa[:, None, None]
        future = fitted.copy()
        future[:, :, :, 1] -= s.dxa[:, None, None]
        future /= np.maximum(surv, 1.0e-10)[:, :, :, None]
    val = future + ip[:, None, :, None] * (aug - future)
    val[s.dead] = [0.0, 1.0]
    aipw = high + phi[:, :, None, None] * diff + r[:, :, None, None] * (val - fitted)
    return Q, aipw


def score_engine(s, w, ip, q, Y):
    # Original g-formula nonresponse recursion. Only continuous terms in S.
    O = Y.shape[2]
    full = Y.copy()
    for o in range(O):
        obs = s.obs[min(o, len(s.obs) - 1)]
        absent = s.live & ~obs
        if absent.any():
            beta = reg(s.U, Y[:, :, o, :], w * obs)
            fill = predict(s.U[absent], beta)
            if s.last:
                fill[:, :, 1] = 0.0
            fill = np.maximum(fill, 0.0)
            full[absent, :, o, :] = fill / np.maximum(1.0, fill.sum(2, keepdims=True))
    b = reg(s.U, full, w)
    base = predict(s.H, b[:-8])
    # Rows in the last 8 coefficients encode (prev,baseline) specific
    # linear and quadratic response. Neither basis has a threshold indicator.
    co1 = b[-8:-4][s.cells]
    co2 = b[-4:][s.cells]
    lowcell = 2 * s.cells + s.low.astype(int)
    M = np.column_stack([s.pattern, s.modified])
    moments = np.zeros((8, 4))
    for j in np.unique(lowcell):
        ix = lowcell == j
        if w[ix].sum() == 0:
            ix = s.low == j % 2
        moments[j] = w[ix] @ M[ix] / w[ix].sum()
    for j in np.unique(s.cells):
        for l in (0, 1):
            if not np.any(lowcell == 2 * j + l):
                ix = s.low == l
                moments[2 * j + l] = w[ix] @ M[ix] / w[ix].sum()

    def piece(a):
        return a[:, 0, None, None, None] * co1 + a[:, 1, None, None, None] * co2

    h = moments[2 * s.cells]
    lo = moments[2 * s.cells + 1]

    def pick(x, ix):
        return x[:, ix if x.shape[1] > 1 else 0]

    G = (
        base[:, :K]
        + piece(h[:, :2])[:, :K]
        + q[:, :, None, None] * piece(lo[:, :2] - h[:, :2])[:, :K]
    )
    natural = pick(base, -2) + pick(piece(s.pattern), -2)
    shift = pick(base, -1) + pick(piece(s.modified), -1)
    em = h[:, 2:] + q[:, 0:1] * (lo[:, 2:] - h[:, 2:])
    GL = pick(base, K) + pick(piece(em), K)
    return np.concatenate([G, GL[:, None], natural[:, None], shift[:, None]], axis=1)


def logit_lmtp(s, w, continuation=None):
    # Logistic sequential regression for fractional responses: factor into
    # P(death), P(limited | survival), and preserve early death as absorbing.
    def model(key, y, wt, target=None):
        if key not in s.lmodels:
            s.lmodels[key] = Logit(s.U, y)
        m = s.lmodels[key]
        m.y = y.astype(float, copy=False)
        fitted = m(wt, shift=s.Ushift)
        return fitted if target is None else fitted[:, target]

    early = model("early", s.dead, w)
    if s.last:
        res = np.empty((s.n, 2, len(s.obs), 2))
        for k, obs in enumerate(s.obs):
            conditional = model(("lim", k), s.Y[:, k, 0], w * obs)
            res[:, :, k, 1] = early
            res[:, :, k, 0] = (1.0 - early) * conditional
    else:
        # Conditional on reaching the second decision. The downstream
        # probabilities of death are common to the functional endpoints.
        res = np.empty((s.n, 2, continuation.shape[2], 2))
        for j in (0, 1):
            d = continuation[:, j, 0, 1]
            late = model(("late", j), d, w * s.reach, j)
            death = early[:, j] + (1.0 - early[:, j]) * late
            for k in range(continuation.shape[2]):
                surv = 1.0 - d
                den = np.divide(
                    continuation[:, j, k, 0], surv, out=np.zeros_like(d), where=surv > 0
                )
                lim = model(("lim", k, j), den, w * s.reach * surv, j)
                res[:, j, k, 1] = death
                res[:, j, k, 0] = (1.0 - death) * lim
    assert np.all(res >= 0) and np.all(res.sum(-1) <= 1.0 + 1.0e-14)
    return res


def step(s, w, current, nextstage=None):
    p, q, r, phi, ip, diag = current
    if s.last:
        Y = s.Y[:, None]
        aug = Y
        Z = Y
        ZL = None
    else:
        early = reg(s.X, s.dead[:, None].astype(float), w)
        s.dx1 = np.clip(s.H @ early[:-3], 0.0, 0.999999)
        s.dx0 = np.clip(s.H @ early[:-3] + s.mod @ early[-3:], 0.0, 0.999999)
        s.dxa = np.where(s.low == 1, s.dx0[:, 0], s.dx1[:, 0])

        def extend(x):
            v = np.zeros((len(w), *x.shape[1:]))
            v[s.reach] = x
            v[s.dead] = [0.0, 1.0]
            return v

        Y, aug, Z, ZL = [extend(x) for x in nextstage]
    OR, A = binary(s, w, ip, q, phi, r, Y, aug)
    S = score_engine(s, w, ip, q, Z)
    return OR, A, S, logit_lmtp(s, w, ZL)


def inputs(d):
    attach(d.s)
    if d.t:
        attach(d.t)
    return d


def ipvalues(d, w, first, second):
    # Unaugmented Hajek weights, preserving the competing event as an outcome.
    s = d.s
    O = len(d.outcomes)
    ip = first[4]
    if d.t:
        t = d.t
        R = first[2].copy()
        R[s.reach] *= second[2]
        G = np.zeros((len(w), O))
        G[s.dead] = 1.0
        G[s.reach] = ip[s.reach] * (second[4] + t.dead[:, None])
        Y = np.zeros((len(w), O, 2))
        Y[s.dead] = [0.0, 1.0]
        Y[s.reach] = t.Y
    else:
        R = first[2]
        G = ip + s.dead[:, None]
        Y = s.Y
    wt = R[:, :, None] * G[:, None, :]
    B = wt.reshape(len(w), -1)
    tar = d.targets.T * w
    total = tar @ B
    ess = total**2 / (tar @ (B * B))
    maxw = np.stack([B[(tar[j] > 0)].max(axis=0) for j in range(1)])
    U = np.stack(
        [tar @ (wt * Y[:, None, :, j]).reshape(len(w), -1) / total for j in range(2)], axis=-1
    )
    return U.reshape(1, K, O, 2), np.stack([ess, maxw], -1).reshape(1, K, O, 2)


def estimate(d, i):
    w = d.freq(i)
    s = d.s
    t = d.t
    f = nuisance(s, w)
    wt = w[s.reach] if t else None
    g = nuisance(t, wt) if t else None
    group = d.targets.T * w
    norm = group / group.sum(axis=1, keepdims=True)

    def avg(x):
        return (norm @ x.reshape(len(w), -1)).reshape(1, *x.shape[1:])

    # Natural-course symptom rates with the same history and survival law.
    calib = [avg(1 - f[0]), avg(1 - s.low)]
    if t:
        G = f[4][:, 0]
        xp = group[:, s.reach] * G[s.reach]
        actual = (xp @ (1.0 - t.low)) / xp.sum(1)
        pred = np.zeros((len(w), 2))
        pred[s.reach, 0] = 1.0 - g[0]
        pred[s.reach, 1] = 1.0
        # The symptom calibration uses the same score moments and survival history.
        sy = np.empty((len(w), 1, 1, 2))
        sy[:, 0, 0, 0] = pred[:, 0]
        sy[:, 0, 0, 1] = s.dead
        z = score_engine(s, w, f[4], f[1], sy)[:, 0, 0]
        m = avg(z)
        m[:, 1] = 1.0 - m[:, 1]
        calib.extend([m[:, 0] / m[:, 1], actual])
    else:
        calib.extend([np.zeros(1), np.zeros(1)])
    downstream = step(t, wt, g) if t else None
    OR, A, S, L = step(s, w, f, downstream)
    ipw, diag = ipvalues(d, w, f, g)
    y = np.concatenate([avg(A), ipw, avg(OR), avg(S), avg(L)], axis=1)
    assert y.shape == (1, len(LABELS), len(d.outcomes), 2)
    z = np.concatenate([1.0 - y.sum(-1, keepdims=True), y], axis=-1)
    if d.code == "elsa9":
        z = z[..., :2] / (1 - z[..., 2:3])
    assert np.isfinite(z).all() and np.max(abs(z.sum(-1) - 1)) < 1.0e-12
    info = np.vstack([f[-1]] + ([g[-1]] if t else []))
    return z[0], diag[0], np.stack(calib, 1)[0], info
