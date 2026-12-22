"""Survival-modified BFGS with closed form integrated intensities and analytic scores."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

B = 100
GRID = np.arange(1, 15) / 20
KEYS = "d0 df dt r0 rf rt h0 hf ht delta0 delta_f delta_t t50 D70 R70 h70".split()
INITIAL = np.array([-3.15, 0.60, 0.25, -1.55, -0.32, -0.28, -4.0, 0.63, 0.82])


def exr(z):
    # log(exprel(z)) and derivative. Taylor expansions avoid 0/0 at zero.
    z = np.asarray(z)
    small = np.abs(z) < 1e-4
    y = np.where(small, 1, z)
    return (
        np.where(small, z / 2 + z * z / 24 - z**4 / 2880, np.log(np.expm1(y) / y)),
        np.where(small, 0.5 + z / 12 - z**3 / 720, -1 / np.expm1(-y) - 1 / y),
    )


def integrated(eta, slope, delta):
    a, b = exr(delta * slope)
    return np.exp(eta + a) * delta, delta * b


def solve(fun, init, H=None, bootstrap=False):
    kw = {"maxiter": 250, "gtol": 2e-7 if bootstrap else 2e-9}
    if H is not None:
        kw["hess_inv0"] = H
    result = minimize(fun, init, jac=True, method="BFGS", options=kw)
    ok = np.isfinite(result.fun) and np.max(np.abs(result.jac)) < 9.95e-7
    if not ok and H is not None:
        return solve(fun, init, None, bootstrap)
    return result, ok


def precondition(fun, x):
    h = 1e-5
    A = np.stack([(fun(x + e)[1] - fun(x - e)[1]) / (2 * h) for e in np.eye(len(x)) * h])
    w, V = np.linalg.eigh(0.5 * (A + A.T))
    inv = (V / np.maximum(w, 1e-6)) @ V.T
    return 0.5 * (inv + inv.T)


def raw(b):
    x, y, z = b
    return np.array([x - 0.8 * y - 7 * z, 4 * y, z / 10])


def values(b):
    b = np.pad(np.array(b, dtype=float), (0, 9 - len(b)), constant_values=np.nan)
    d, r, h = map(raw, b.reshape(3, 3))
    x, y, z = d - r
    t = -(x + y / 2) / z if abs(z) > 1e-9 else np.nan
    return np.r_[d, r, h, x, y, z, t, np.exp(b[::3])]


def curve(y, f=GRID):
    return (logit(f) - y[9] - y[10] * f) / y[11] if abs(y[11]) > 1e-9 else np.full_like(f, np.nan)


def quant(x):
    x = x[np.isfinite(x)]
    return np.percentile(x, [2.5, 97.5]).tolist() if len(x) >= 80 else None


def report(y, boots):
    result = dict(
        point=dict(zip(KEYS, y)),
        ci95={k: quant(b) for k, b in zip(KEYS, boots.T)},
        nullcline=dict(
            f=GRID.tolist(),
            age=curve(y).tolist(),
            ci95=[quant(s) for s in np.array([curve(a) for a in boots]).T],
        ),
        delta_f_above_4=bool(y[10] > 4),
        folds=[],
        delta_t_positive=bool(y[11] > 0),
    )
    if y[10] > 4:
        for f in (0.5 - np.sqrt(0.25 - 1 / y[10]), 0.5 + np.sqrt(0.25 - 1 / y[10])):
            result["folds"].append(dict(f=f, age=curve(y, f)))
    if not result["ci95"]["delta_t"] or np.prod(result["ci95"]["delta_t"]) <= 0:
        result["unstable_ratio"] = True
    return result


class Likelihood:
    def __init__(self, d, matrix=False):
        self.matrix = matrix
        self.h = int(d.dead.sum()) >= 10
        self.fam = d.cluster.to_numpy(int)
        self.n = len(d)
        self.codes, idx = np.asarray([], int), None
        # Exact grouping on predictor triples. Reweight original families before aggregation.
        triples = np.rec.fromarrays([d.age.to_numpy(), d.f.to_numpy(), d.dt.to_numpy()])
        _, idx, codes = np.unique(triples, return_index=True, return_inverse=True)
        self.codes = codes.ravel()
        self.m = len(idx)
        self.A = (d.age.to_numpy()[idx] - 70) / 10
        self.F = (d.f.to_numpy()[idx] - 0.2) * 4
        self.d = d.dt.to_numpy()[idx]
        self.ud, self.uc = np.unique(self.d, return_inverse=True)
        self.cols = np.array(
            [
                d.n00,
                d.n01,
                d.n11,
                d.n10,
                d.surv & (~d.dead | d.exact),
                d.exact & d.surv,
                d.dead & ~d.exact & d.surv,
            ],
            float,
        )
        self.set_weights(None)

    def set_weights(self, weights):
        w = weights[self.fam] if weights is not None else 1.0
        self.z = [np.bincount(self.codes, weights=v * w, minlength=self.m) for v in self.cols]

    def __call__(self, b):
        g = np.zeros_like(b)
        F, A, d = self.F, self.A, self.d
        ll = 0.0
        if np.max(abs(b)) > 60:
            return 1e12 + float(b @ b), 2 * b
        if self.matrix:
            ld = b[0] + b[1] * F + b[2] * A
            lr = b[3] + b[4] * F + b[5] * A
            p = expit(ld - lr)
            q = expit(lr - ld)
            u = (np.exp(ld) + np.exp(lr)) * d
            u = np.clip(u, 1e-250, 600.0)
            same = np.exp(-u)
            anychange = -np.expm1(-u)
            s00 = q + p * same
            s11 = p + q * same
            n00, n01, n11, n10 = self.z[:4]
            ll = (
                n00 @ np.log(s00)
                + n11 @ np.log(s11)
                + n01 @ np.log(p * anychange)
                + n10 @ np.log(q * anychange)
            )
            wd = n01 - n00 * p * anychange / s00
            wr = n10 - n11 * q * anychange / s11
            a = (wd + wr) * u / np.expm1(u)
            diff = wd * q - wr * p
            for i, z in [(0, diff + p * a), (3, q * a - diff)]:
                g[i : i + 3] = (z.sum(), z @ F, z @ A)
        for i in range(6 if self.matrix else 0, len(b), 3):
            intercept, bf, bt = b[i : i + 3]
            eta = intercept + bf * F + bt * A
            u, du = exr(self.ud * (bt / 10))
            I = np.exp(eta + u[self.uc]) * d
            q = self.z[2 * (i // 3)]
            j = self.z[2 * (i // 3) + 1 if i < 6 else 6]
            ll += j @ np.log(-np.expm1(-I)) - q @ I
            s = j * (I / np.expm1(np.minimum(I, 600))) - q * I
            tail = (s * d) @ du[self.uc] / 10
            if i == 6:
                exact = self.z[5]
                ll += exact @ (eta + bt * (d / 10))
                s += exact
                tail += exact @ d / 10
            g[i : i + 3] = (s.sum(), s @ F, s @ A + tail)
        return -ll / self.n, -g / self.n


def weights(seed, k, n):
    rng = np.random.default_rng([seed, k])
    return np.bincount(rng.integers(n, size=n), minlength=n)
