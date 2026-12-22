"""Derived dynamics, paired inference, and small-k random-effects synthesis."""

import numpy as np
from scipy.special import expit, logit, ndtr
from scipy.stats import t as student
from scipy.optimize import minimize_scalar
from src.harmonization.panel_builder import N

RAW = "d0 df dt r0 rf rt h0 hf ht".split()
CORE = [
    "delta_f",
    "delta_t",
    "delta0",
    "t20",
    "D70",
    "R70",
    "h70",
    "t10",
    "t30",
    "t50",
    "W1040",
    "W1050",
    "f70",
]


def derive(x):
    x = np.atleast_2d(np.asarray(x, dtype=float))
    y = dict(zip(RAW, x.T))
    a, b, c = (x[:, :3] - x[:, 3:6]).T
    y.update(delta0=a, delta_f=b, delta_t=c)
    for j, k in enumerate(["D70", "R70", "h70"]):
        y[k] = np.exp(x[:, j * 3 : j * 3 + 3] @ np.array([1.0, 0.2, 70.0]))

    def age(q):
        return (logit(q) - a - b * q) / np.where(abs(c) > 1e-9, c, np.nan)

    for u in [10, 20, 30, 40, 50]:
        y["t" + str(u)] = age(u / 100.0)
    y["W1040"] = y["t40"] - y["t10"]
    y["W1050"] = y["t50"] - y["t10"]
    minus = 0.5 - np.sqrt(np.maximum(0, 0.25 - 1 / np.where(b > 4, b, 4)))
    for q, m in [("minus", minus), ("plus", 1 - minus)]:
        y["fold_f_" + q] = np.where(b > 4, m, np.nan)
        y["fold_t_" + q] = np.where(b > 4, age(m), np.nan)
    # Left stable root unless there is no intersection on that branch.
    r = a + 70 * c
    lower = (b > 4) & (logit(minus) >= r + minus * b)
    lo = np.where((b > 4) & ~lower, 1 - minus, 0.0)
    hi = np.where(lower, minus, 1.0)
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        positive = mid >= expit(r + b * mid)
        hi = np.where(positive, mid, hi)
        lo = np.where(positive, lo, mid)
    y["f70"] = np.where(np.isfinite(r), 0.5 * (lo + hi), np.nan)
    return y


def summary(arr):
    arr = np.asarray(arr, dtype=float)
    point = arr[0]
    a = arr[1:]
    a = a[np.isfinite(a)]
    n = len(a)
    s = dict(
        estimate=point,
        ci95=None,
        se=None,
        p=None,
        z=None,
        bootstrap_mean=None,
        valid=N(n) if len(arr) > 1 else None,
    )
    if not np.isfinite(point) or n < max(20, 0.8 * (len(arr) - 1)):
        return s
    se = a.std(ddof=1)
    s.update(se=se, bootstrap_mean=a.mean(), ci95=np.percentile(a, [2.5, 97.5]))
    if se > 1e-12:
        s.update(z=point / se, p=2 * ndtr(-abs(point / se)))
    return s


def table(y):
    return {k: summary(x) for k, x in y.items() if np.isfinite(x[0])}


def minus(x, y):
    return {k: x[k] - y[k] for k in x if k in y and not k.startswith("fold_")}


def compare(items, pairs):
    return {a + "_" + b: minus(items[a], items[b]) for a, b in pairs if a in items and b in items}


PAIRS = [
    ("G1", "G0"),
    ("G2", "G0"),
    ("G2", "G1"),
    ("G3", "G0"),
    ("G3", "G1"),
    ("G3", "G2"),
    ("PP_only", "PC_only"),
    ("PP_only", "G1"),
    ("PC_only", "G1"),
    ("edu1", "edu3"),
    ("edu2", "edu3"),
    ("wealth1", "wealth3"),
    ("wealth2", "wealth3"),
    ("G2", "G0_clean"),
    ("edu1", "edu23"),
]
JOINT = [
    ("low_G2", "high_G0"),
    ("high_G2", "high_G0"),
    ("low_G2", "low_G0"),
    ("low_G0", "high_G0"),
    ("low_G2", "high_G2"),
    ("low_G1", "high_G1"),
]


def record(m, contrast=None):
    return dict(
        models={a: table(b) for a, b in m.items()},
        contrasts={a: table(b) for a, b in (contrast or compare(m, PAIRS)).items()},
    )


def synth(y, v):
    k = len(y)
    df = k - 1
    w = 1 / v
    Q = w @ ((y - (w @ y / w.sum())) ** 2)
    denom = w.sum() - w @ w / w.sum()
    dl = max(0.0, (Q - df) / denom)
    I2 = 100 * max(0, 1 - df / max(Q, 1.0e-18))

    def obj(x):
        s = v + x
        w = 1 / s
        return np.log(s).sum() + np.log(w.sum()) + w @ ((y - w @ y / w.sum()) ** 2)

    high = max(np.var(y, ddof=1) * 10, np.max(v) * 2, 1e-12)
    fit = minimize_scalar(
        lambda x: obj(x * high), method="bounded", bounds=(0, 1), options={"xatol": 1.0e-11}
    )
    reml = 0.0 if obj(0) <= fit.fun else fit.x * high

    def pool(tau, knapp):
        w = 1 / (v + tau)
        mu = w @ y / w.sum()
        s = w @ ((y - mu) ** 2) / df if knapp else 1.0
        se = np.sqrt(s / w.sum())
        z = abs(mu) / se if se > 0 else np.inf
        # HKSJ without the ad hoc max(1,q) modification.
        cut = student.ppf(0.975, df) if knapp else 1.95996398454
        return dict(
            estimate=mu,
            se=se,
            ci95=[mu - cut * se, mu + cut * se],
            tau2=tau,
            Q=Q,
            I2=I2,
            k=k,
            p=2 * student.sf(z, df) if knapp else 2 * ndtr(-z),
            scale=s,
        )

    return dict(DL=pool(dl, False), REML=pool(reml, True))


def combine(values, loo):
    vals = {
        c: t
        for c, t in values.items()
        if t.get("estimate") is not None
        and t.get("se") is not None
        and t["se"] > 1e-12
        and np.isfinite(t["se"])
    }
    if len(vals) < 2:
        return None
    y = np.array([r["estimate"] for r in vals.values()])
    v = np.square([r["se"] for r in vals.values()])
    z = synth(y, v)
    z["cohorts"] = list(vals)
    if loo and len(y) >= 3:
        z["LOO"] = {c: synth(np.delete(y, j), np.delete(v, j)) for j, c in enumerate(vals)}
    return z
