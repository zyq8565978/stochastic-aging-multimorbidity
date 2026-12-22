"""Unchanged primary design and separable mortality objective."""

import numpy as np
from src.stochastic_dynamics.ode_model import INITIAL, exr


class Block:
    """One separable term. Use exact strata and tabulate only observed changes."""

    def __init__(self, d, kind, X, slopes):
        if kind == 0:
            a, b, e = d.n00, d.n01, np.zeros(len(d))
        elif kind == 1:
            a, b, e = d.n11, d.n10, np.zeros(len(d))
        else:
            a = d.surv & (~d.dead | d.exact)
            b = d.dead & ~d.exact & d.surv
            e = d.exact & d.surv
            deaths = X.to_numpy().T @ (d.surv & d.dead).to_numpy(float)
            labels = [k for k, n in zip(X.columns, deaths) if n >= 10]
            X = X[labels]
            slopes = [k for k in slopes if k in labels]
        self.labels = list(X)
        self.slopes = slopes
        self.kind = kind
        self.p = len(X.columns)
        self.q = len(slopes)
        self.initial = np.zeros(self.p + 2 * self.q)
        self.initial[[0, self.p, self.p + self.q]] = INITIAL[kind * 3 : kind * 3 + 3]
        ix = self.rows = np.flatnonzero(np.asarray(a, dtype=float) + np.asarray(b, dtype=float) > 0)
        self.a = np.asarray(a, dtype=float)[ix]
        self.change = np.flatnonzero(np.asarray(b)[ix])
        self.b = np.asarray(b, dtype=float)[ix][self.change]
        self.e = np.asarray(e, dtype=float)[ix]
        A = X.to_numpy()[ix].astype(np.int32)
        # HBS is the last column and can have five levels.
        assert "HBS" not in X or self.labels[-1] == "HBS"
        code = A @ (1 << np.arange(A.shape[1]))
        un, j, i = np.unique(code, return_index=True, return_inverse=True)
        self.i = i.ravel()
        self.Z = A[j].astype(float)
        self.V = self.Z[:, [self.labels.index(k) for k in slopes]]
        self.VT = self.V.copy()
        if "HBS" in slopes:
            self.VT[:, slopes.index("HBS")] = 0.0
        self.F = (d.f.to_numpy()[ix] - 0.2) * 4
        self.T = (d.age.to_numpy()[ix] - 70.0) / 10
        self.dt = d.dt.to_numpy()[ix]
        u, v = np.unique(self.dt, return_inverse=True)
        link, rev = np.unique(self.i * len(u) + v.ravel(), return_inverse=True)
        self.li = link // len(u)
        self.ld = u[link % len(u)] / 10
        self.rev = rev.ravel()

    def set(self, w):
        s = w[self.rows]
        self.y = self.a * s
        self.x = self.b * s[self.change]
        if self.kind == 2:
            self.event = self.e * s

    def __call__(self, b):
        p, q = self.p, self.q
        i = self.i
        c = self.Z @ b[:p]
        s = self.V @ b[p : p + q]
        t = self.VT @ b[p + q :]
        eta = c[i] + self.F * s[i] + self.T * t[i]
        r, dr = exr(self.ld * t[self.li])
        I = np.exp(eta + r[self.rev]) * self.dt
        obs = I[self.change]
        score = -self.y * I
        ll = score.sum() + self.x @ np.log(-np.expm1(-obs))
        score[self.change] += self.x * (obs / np.expm1(np.minimum(obs, 600)))
        tt = score * (dr * self.ld)[self.rev]
        if self.kind == 2:
            ll += self.event @ (eta + t[i] * (self.dt / 10))
            score += self.event
            tt += self.event * self.dt / 10
        g = np.concatenate(
            (
                self.Z.T @ np.bincount(i, score),
                self.V.T @ np.bincount(i, score * self.F),
                self.VT.T @ np.bincount(i, score * self.T + tt),
            )
        )
        return ll, g

    def transform(self, arr):
        # centered log intensities to raw intercepts and per-year/f slopes
        raw = np.zeros((len(arr), self.p, 3))
        raw[:, :, 0] = arr[:, : self.p]
        idx = [self.labels.index(k) for k in self.slopes]
        raw[:, idx, 1] = arr[:, self.p : self.p + self.q] * 4
        raw[:, idx, 2] = arr[:, self.p + self.q :] / 10
        raw[:, :, 0] -= 0.2 * raw[:, :, 1] + 70 * raw[:, :, 2]
        return raw
