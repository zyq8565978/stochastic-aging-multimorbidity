"""Nonlinear feedback in the fixed-origin two-state ODE, with paired household refits."""

from src.config import BOOTSTRAP_REPS


import numpy as np
from src.harmonization.cohort_setup import masks, setup
from src.harmonization.runtime_utils import N, OUT, WORK, describe, dump, load, seed, serial
from src.stochastic_dynamics.ode_model import exr, precondition, values, weights
from src.stochastic_dynamics.ode_engines import DRAWS, Engine, numerical, ode_map, solve_model
from src.stochastic_dynamics.meta_synthesis import summary

GROUPS = ["overall", "S0_clean"]


class Quadratic(Engine):
    def __init__(self, s):
        super().__init__(s, "ode", 8)
        self.W = self.F**2
        # In the quadratic model the two risk sets support mortality in both models.
        assert self.h

    def __call__(self, b):
        assert len(b) == 11
        if np.max(abs(b)) > 55:
            return 1.0e10 + b @ b, 2 * b
        d, F, A, W = self.d, self.F, self.A, self.W
        g = np.zeros_like(b)
        ld = b[0] + b[1] * F + b[2] * A + b[9] * W
        lr = b[3] + b[4] * F + b[5] * A + b[10] * W
        p, q, u, v, w, x, y, z, r, s = ode_map(ld, lr, b[2], b[5], d, self.steps)
        a, j, l, k = self.z[:4]
        if min(np.min(p), np.min(q)) <= 0 or max(np.max(p), np.max(q)) >= 1:
            return 1.0e10 + b @ b, 2 * b
        ll = a @ np.log1p(-p) + l @ np.log1p(-q) + j @ np.log(p) + k @ np.log(q)
        L = j / p - a / (1 - p)
        M = k / q - l / (1 - q)
        D = L * u + M * w
        R = L * v + M * x
        g[:6] = (D.sum(), D @ F, D @ A + L @ y + M @ r, R.sum(), R @ F, R @ A + L @ z + M @ s)
        g[9:] = (D @ W, R @ W)
        alpha, beta, t = b[6:9]
        eta = alpha + beta * F + t * A
        logI, dr = exr(self.ud * (t / 10))
        I = np.exp(eta + logI[self.uc]) * d
        a, e, j = self.z[4:]
        ll += j @ np.log(-np.expm1(-I)) - a @ I + e @ (eta + t * (d / 10))
        score = j * (I / np.expm1(np.minimum(I, 600))) - a * I
        tail = (score * d) @ dr[self.uc] / 10 + e @ d / 10
        score += e
        g[6:9] = (score.sum(), score @ F, score @ A + tail)
        return -ll / self.n, -g / self.n


def standardized(linear):
    # Expand primary linear rates as the exactly nested quadratic model.
    l = np.asarray(linear, float).reshape(3, 3).copy()
    l[:, 0] += l[:, 1] * 0.2 + l[:, 2] * 70
    l[:, 1] /= 4
    l[:, 2] *= 10
    return np.r_[l.ravel(), 0.0, 0.0]


def coef(b):
    # D,R quadratic terms are coefficients of f squared in original units.
    a = np.r_[values(b[:9])[:9], 16 * b[9:]]
    a[[0, 3]] += 0.64 * b[9:]
    a[[1, 4]] -= 6.4 * b[9:]
    return a


def prob(b, F, T, G):
    f, t, dt = [np.asarray(x, float) for x in [F, T, G]]
    ld = b[0] + b[1] * f + b[2] * t + b[9] * f**2
    lr = b[3] + b[4] * f + b[5] * t + b[10] * f**2
    D = np.exp(ld)
    R = np.exp(lr)
    h = dt / 8
    p = q = 0.0
    for i in range(8):
        a = D * np.exp(b[2] * (i + 0.5) * h)
        r = R * np.exp(b[5] * (i + 0.5) * h)
        S = a + r
        v = -np.expm1(-h * S)
        p = p * (1 - v) + v * a / S
        q = q * (1 - v) + v * r / S
    return p, q


def check_prob(obj, b):
    F = obj.F
    A = obj.A
    pd1 = ode_map(
        b[0] + b[1] * F + b[2] * A + b[9] * F**2,
        b[3] + b[4] * F + b[5] * A + b[10] * F**2,
        b[2],
        b[5],
        obj.d,
    )[:2]
    pd2 = prob(coef(b), F / 4 + 0.2, A * 10 + 70, obj.d)
    return float(np.max(abs(np.stack(pd1) - np.stack(pd2))))


def solve_curve(c, s, n, lin, B):
    obj = Quadratic(s)
    ini = standardized(lin)
    f, g = obj(ini)
    a, b = Engine(s, "ode")(ini[:9])
    nested = max(abs(f - a), max(abs(g[:9] - b)))
    assert nested < 1.0e-10
    res, ok = solve_model(obj, ini, precondition(obj, ini))
    if not ok:
        res, ok = solve_model(obj, ini)
    if not ok:
        raise ArithmeticError("quadratic fit")
    err = numerical(obj, res.x)
    delta = check_prob(obj, res.x)
    assert err < 1e-8 and delta < 1.0e-10 and res.fun <= f + 1.0e-9
    mat = np.full((B + 1, 11), np.nan)
    mat[0] = coef(res.x)
    norm = []
    if B:
        H = precondition(obj, res.x)
        for i in range(B):
            obj.set_weights(weights(seed(c), i, n))
            r, yes = solve_model(obj, res.x, H, True)
            if not yes:
                r, yes = solve_model(obj, res.x, None, True)
            if yes:
                mat[i + 1] = coef(r.x)
                norm.append(float(max(abs(r.jac))))
    qa = describe(s)
    qa.update(
        status="ok",
        point_converged=ok,
        gradient_max=float(max(abs(res.jac))),
        gradient_error=err,
        nested_error=nested,
        probability_error=delta,
        logLik=-res.fun * len(s),
        bootstrap_gradient_max=max(norm, default=None),
        requested=B,
        successful=len(norm) if B else None,
        rate=len(norm) / B if B else None,
    )
    return mat, qa, res.x


def score(s, lin, x):
    obj = Quadratic(s)
    n = s.pid.nunique()
    m = len(s)
    assert n >= 10
    out = dict(people=N(n), intervals=N(m))
    for k, b, key in [(9, standardized(lin), "linear"), (11, x, "quadratic")]:
        ll = -obj(b)[0] * m
        out[key] = dict(
            logLik=ll,
            bic=-2 * ll + k * np.log(n),
            bic_intervals=-2 * ll + k * np.log(m),
            nll_per_person=-ll / n,
            nll_per_interval=-ll / m,
        )
    out["difference"] = {t: v - out["linear"][t] for t, v in out["quadratic"].items()}
    return out


def realroots(poly, low, high):
    return [z.real for z in np.roots(poly) if abs(z.imag) < 1.0e-9 and low < z.real < high]


def extreme(b, c, low=0.05, high=0.5):
    # M(f) = (b+c*f)*f*(1-f). Include every stationary point and both endpoints.
    if not np.isfinite(b + c):
        return np.nan, np.nan
    pts = np.array([low, high] + realroots([-3 * c, 2 * (c - b), b], low, high))
    vals = (b + c * pts) * pts * (1 - pts)
    idx = np.argmax(vals)
    return vals[idx], pts[idx]


def ranges(b, c, cut=1.0):
    edges = [0.05] + sorted(realroots([-c, c - b, b, -cut], 0.05, 0.50)) + [0.50]
    out = []
    for x, y in zip(edges, edges[1:]):
        f = (x + y) / 2
        if (b + c * f) * f * (1 - f) > cut:
            out.append(
                dict(
                    low=x,
                    high=y,
                    include_low=bool(x == 0.05 and (b + c * x) * x * (1 - x) > cut),
                    include_high=bool(y == 0.50 and (b + c * y) * y * (1 - y) > cut),
                )
            )
    return out


def curves(mat):
    b = mat[:, 1] - mat[:, 4]
    c = 2 * (mat[:, 9] - mat[:, 10])
    vals = dict(zip("d0 df dt r0 rf rt h0 hf ht df2 rf2".split(), mat.T))
    vals.update(
        delta_f=b,
        delta_f2=c / 2,
        delta_eff20=b + 0.2 * c,
        delta_eff_max=np.maximum(b + 0.05 * c, b + 0.50 * c),
        delta_eff_max_low=np.maximum(b + 0.05 * c, b + 0.20 * c),
        delta_eff_max_high=np.maximum(b + 0.20 * c, b + 0.50 * c),
        D70=np.exp(mat[:, 0] + mat[:, 1] * 0.2 + mat[:, 2] * 70 + mat[:, 9] * 0.04),
        R70=np.exp(mat[:, 3] + mat[:, 4] * 0.2 + mat[:, 5] * 70 + mat[:, 10] * 0.04),
    )
    for name, low, high in [("", 0.05, 0.50), ("_low", 0.05, 0.20), ("_high", 0.2, 0.50)]:
        val, f = np.array([extreme(u, v, low, high) for u, v in zip(b, c)]).T
        vals["Mmax" + name] = val
        vals["f_at_max" + name] = f
    stats = {k: summary(v) for k, v in vals.items()}
    for k in (
        "Mmax",
        "Mmax_low",
        "Mmax_high",
        "delta_f",
        "delta_eff20",
        "delta_eff_max",
        "delta_eff_max_low",
        "delta_eff_max_high",
    ):
        y = vals[k][1:]
        y = y[np.isfinite(y)]
        cut = 1 if k.startswith("M") else 4
        stats[k]["above" + str(cut)] = float(np.mean(y > cut))
    # Approximate simultaneous band. Bound absolute bootstrap deviation over the full continuum.
    dev = np.array(
        [
            max(extreme(db, dc)[0], extreme(-db, -dc)[0])
            for db, dc in zip(b[1:] - b[0], c[1:] - c[0])
        ]
    )
    width = float(np.nanpercentile(dev, 95))
    lo = vals["Mmax_low"]
    hi = vals["Mmax_high"]
    ok = np.isfinite(lo[1:] + hi[1:])
    region = dict(
        point=ranges(b[0], c[0]),
        simultaneous_lower=ranges(b[0], c[0], 1 + width),
        sup_deviation95=width,
        high_only=bool(lo[0] <= 1 < hi[0]),
        high_only_boot=np.mean(((lo[1:] <= 1) & (hi[1:] > 1))[ok]),
        high_only_simultaneous=bool(lo[0] + width <= 1 < hi[0] - width),
    )
    profile = []
    for f in np.arange(5, 51) / 100:
        d = b + c * f
        m = d * f * (1 - f)
        profile.append(
            dict(
                f=f, delta_eff=summary(d), M=summary(m), simultaneous95=[m[0] - width, m[0] + width]
            )
        )
    return dict(metrics=stats, regions=region, profile=profile)


def run(c):
    d, v, *_ = setup(c)
    n = int(v.cluster.max() + 1)
    records = {}
    draws = {}
    old = load(OUT / "dynamics.json")["cohorts"][c]
    with np.load(OUT / "draws" / f"{c}_ode.npz", allow_pickle=False) as z:
        original = {key: z[key][0] for key in GROUPS}
    group = masks(d)
    tg = masks(d, True)
    for key in GROUPS:
        train = d.loc[~d.test & tg[key]]
        test = d.loc[d.test & tg[key]]
        s = d.loc[group[key]]
        lin = old["train"]["ode"][key]
        tb, tq, tx = solve_curve(c, train, n, lin, 0)
        scores = dict(train=score(train, lin, tx), holdout=score(test, lin, tx))
        assert (
            abs(scores["train"]["linear"]["logLik"] - old["qc"]["train"]["ode"][key]["logLik"])
            < 1.0e-6
        )
        draws[key], qa, x = solve_curve(c, s, n, original[key], min(BOOTSTRAP_REPS, 100))
        scores["full"] = score(s, original[key], x)
        assert abs(scores["full"]["linear"]["logLik"] - old["qc"]["ode"][key]["logLik"]) < 1.0e-6
        records[key] = dict(
            train_beta=tb[0], qa=qa, train_qa=tq, scores=scores, **curves(draws[key])
        )
        print(
            "Quadratic",
            c,
            key,
            "re-fit",
            qa["rate"],
            "gradient_error",
            qa["gradient_error"],
            flush=True,
        )
    np.savez_compressed(DRAWS / f"{c}_nonlinear.npz", **draws)
    dump(WORK / f"{c}_nonlinear.json", records)
    return serial(records)
