"""Paired, exact household refits. No linearized bootstrap."""

from src.config import BOOTSTRAP_REPS
import numpy as np
from src.harmonization.cohort_setup import PRIMARY, masks, setup
from src.harmonization.runtime_utils import OUT, WORK, describe, dump, seed
from src.stochastic_dynamics.ode_model import weights
from src.stochastic_dynamics.ode_model import Likelihood, INITIAL, precondition, values, exr
from scipy.optimize import minimize

DRAWS = OUT / "draws"

B = BOOTSTRAP_REPS


def ode_map(ld, lr, td, tr, dt, n=8):
    # Differentiate two exact frozen-age maps per slice. Each pair of outputs
    # has four derivatives wrt log D, log R and their standardized age slopes.
    h = dt / n
    a = np.exp(ld + td * (h / 20)) * h
    b = np.exp(lr + tr * (h / 20)) * h
    inc = np.exp(td * (h / 10))
    dec = np.exp(tr * (h / 10))
    p = q = u = v = w = x = y = z = r = s = 0.0
    for j in range(n):
        t = (j + 0.5) * h / 10
        total = a + b
        E = np.exp(-total)
        F = (1 - E) / total
        # Handle very small total safely away from the fitted parameter range.
        if total.min() < 1e-5:
            F = -np.expm1(-total) / total
        df = (E - F) / total
        i = a * df - E * p
        l = b * df - E * q
        ua = (i + F) * a
        ub = i * b
        va = l * a
        vb = (l + F) * b
        u = u * E + ua
        v = v * E + ub
        w = w * E + va
        x = x * E + vb
        y = y * E + ua * t
        z = z * E + ub * t
        r = r * E + va * t
        s = s * E + vb * t
        p = p * E + a * F
        q = q * E + b * F
        a = a * inc
        b = b * dec
    return p, q, u, v, w, x, y, z, r, s


class Engine(Likelihood):
    def __init__(self, s, kind, n=8):
        self.kind = kind
        self.steps = n
        super().__init__(s, kind == "ctmc")
        self.h = int((s.dead & s.surv).sum()) >= 10

    def __call__(self, b):
        if self.kind != "ode":
            return super().__call__(b)
        if np.max(abs(b)) > 55:
            return 1.0e10 + b @ b, 2 * b
        d, F, A = self.d, self.F, self.A
        g = np.zeros_like(b)
        ld = b[0] + b[1] * F + b[2] * A
        lr = b[3] + b[4] * F + b[5] * A
        p, q, u, v, w, x, y, z, r, s = ode_map(ld, lr, b[2], b[5], d, self.steps)
        a, j, l, k = self.z[:4]
        if np.min(p) <= 0 or np.min(q) <= 0 or np.max(p) >= 1 or np.max(q) >= 1:
            return 1.0e10 + b @ b, 2 * b
        ll = a @ np.log1p(-p) + l @ np.log1p(-q) + j @ np.log(p) + k @ np.log(q)
        L = j / p - a / (1 - p)
        M = k / q - l / (1 - q)
        D = L * u + M * w
        R = L * v + M * x
        g[:6] = (D.sum(), D @ F, D @ A + L @ y + M @ r, R.sum(), R @ F, R @ A + L @ z + M @ s)
        if len(b) == 9:
            alpha, beta, t = b[6:]
            eta = alpha + beta * F + t * A
            logI, dr = exr(self.ud * (t / 10))
            I = np.exp(eta + logI[self.uc]) * d
            a, e, j = self.z[4:]
            ll += j @ np.log(-np.expm1(-I)) - a @ I + e @ (eta + t * (d / 10))
            score = j * (I / np.expm1(np.minimum(I, 600))) - a * I
            tail = (score * d) @ dr[self.uc] / 10 + e @ d / 10
            score += e
            g[6:] = (score.sum(), score @ F, score @ A + tail)
        return -ll / self.n, -g / self.n


def solve_model(obj, start, H=None, boot=False):
    opts = dict(maxiter=220, gtol=6.0e-8 if boot else 1.0e-9)
    if H is not None:
        opts["hess_inv0"] = H
    r = minimize(obj, start, method="BFGS", jac=True, options=opts)
    if np.max(abs(r.jac)) >= 9.0e-8:
        v = r.x
        for i in range(4):
            v = v - precondition(obj, v) @ obj(v)[1]
            t, g = obj(v)
            if np.isfinite(t) and max(abs(g)) < max(abs(r.jac)) and t <= r.fun + 1.0e-10:
                r.x, r.fun, r.jac = v, t, g
            if max(abs(r.jac)) < 8.0e-8:
                break
    return r, bool(np.isfinite(r.fun) and max(abs(r.jac)) < 1.0e-7)


def numerical(obj, b):
    # Five-point centered gradient at a non-stationary location.
    t = b + np.linspace(-0.03, 0.04, len(b))

    def ff(x):
        return obj(x)[0]

    h = 1.5e-4
    g = np.array(
        [
            (ff(t - 2 * e) - 8 * ff(t - e) + 8 * ff(t + e) - ff(t + 2 * e)) / (12 * h)
            for e in np.eye(len(t)) * h
        ]
    )
    return float(np.max(abs(g - obj(t)[1])))


def one(c, s, kind, n, B=BOOTSTRAP_REPS, steps=8):
    qa = describe(s)
    if (
        min(
            s.pid.nunique(),
            s.loc[s.n01.gt(0), "pid"].nunique(),
            s.loc[s.n10.gt(0), "pid"].nunique(),
        )
        < 10
    ):
        return None, dict(**qa, status="insufficient")
    obj = Engine(s, kind, steps)
    ini = INITIAL[: 9 if obj.h else 6].copy()
    res, ok = solve_model(obj, ini)
    if not ok:
        res, ok = solve_model(obj, ini, precondition(obj, ini))
    if not ok:
        raise ArithmeticError("point")
    err = numerical(obj, res.x)
    assert err < 1.0e-8
    a = np.full((B + 1, 9), np.nan)
    a[0] = values(res.x)[:9]
    norm = []
    if B:
        H = precondition(obj, res.x)
        for i in range(B):
            counts = weights(seed(c), i, n)
            obj.set_weights(counts)
            r, ok = solve_model(obj, res.x, H, True)
            if not ok:
                r, ok = solve_model(obj, res.x, None, True)
            if ok:
                a[i + 1] = values(r.x)[:9]
                norm.append(float(max(abs(r.jac))))
                if obj.h and obj.z[5].sum() + obj.z[6].sum() < 10:
                    a[i + 1, 6:] = np.nan
    qa.update(
        status="ok" if obj.h else "DR_only",
        point_converged=True,
        gradient_max=float(max(abs(res.jac))),
        gradient_error=err,
        logLik=-res.fun * len(s),
        bootstrap_gradient_max=max(norm, default=None),
        requested=B,
        successful=len(norm) if B else None,
        rate=len(norm) / B if B else None,
    )
    return a, qa


def train(c):
    d, v, *_ = setup(c)
    n = int(v.cluster.max() + 1)
    out = {}
    qa = {}
    for kind in ["integral", "ctmc", "ode"]:
        out[kind] = {}
        qa[kind] = {}
        groups = masks(d, True)
        for g in PRIMARY:
            s = d.loc[~d.test & groups[g]]
            a, qa[kind][g] = one(c, s, kind, n, 0)
            out[kind][g] = a[0]
    dump(WORK / f"{c}_train.json", out)
    dump(WORK / f"{c}_train_qc.json", qa)


def fitcore(c, kind):
    d, v, *_ = setup(c)
    n = int(v.cluster.max() + 1)
    groups = masks(d)
    draws = {}
    qc = {}
    keys = PRIMARY + (
        ["S0_iso", "P1_cross", "PP_1", "PC_1", "P1_both", "P0_both", "PP", "PC"]
        if kind == "ode"
        else []
    )
    for g in keys:
        a, qc[g] = one(c, d.loc[groups[g]], kind, n)
        if a is not None:
            draws[g] = a
    np.savez_compressed(DRAWS / f"{c}_{kind}.npz", **draws)
    dump(WORK / f"{c}_{kind}_qc.json", qc)
