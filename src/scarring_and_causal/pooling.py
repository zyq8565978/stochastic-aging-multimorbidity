"""Within-cohort paired percentile bootstrap and REML modified HK inference."""

from functools import lru_cache

import numpy as np
from scipy.special import ndtr
from scipy.stats import t as student

from src.config import BOOTSTRAP_REPS
from src.harmonization.panel_builder import N
from src.harmonization.runtime_utils import serial
from src.stochastic_dynamics.meta_synthesis import synth


@lru_cache(None)
def cut(df):
    return float(student.ppf(0.975, df))


def infer(arr, shared=None):
    a = np.asarray(arr, float)
    assert a.ndim in (1, 2) and a.shape[-1] == BOOTSTRAP_REPS + 1
    if a.ndim == 2 and len(a) == 1:
        a = a[0]
    if a.ndim == 1:
        ok = a[1:][np.isfinite(a[1:])]
        if len(ok) < max(2, 0.8 * BOOTSTRAP_REPS) or not np.isfinite(a[0]):
            return dict(estimate=None, lower=None, upper=None, valid=N(len(ok)), k=1)
        lo, hi = np.percentile(ok, [2.5, 97.5])
        se = ok.std(ddof=1)
        return dict(
            estimate=float(a[0]),
            lower=float(lo),
            upper=float(hi),
            se=float(se),
            p=float(2 * ndtr(-abs(a[0]) / se)) if se > 1e-14 else None,
            valid=len(ok),
            k=1,
        )
    k = len(a)
    y = a[:, 0]
    cnt = np.isfinite(a[:, 1:]).sum(1)
    v = np.nanvar(a[:, 1:], axis=1, ddof=1)
    if not np.isfinite(y).all() or min(cnt) < max(2, 0.8 * BOOTSTRAP_REPS):
        return dict(estimate=None, lower=None, upper=None, k=k, valid=N(min(cnt)))
    if np.all(np.abs(a) < 1e-14):
        return dict(
            estimate=0.0, lower=0.0, upper=0.0, se=0.0, k=k, valid=int(min(cnt)), hk_scale=1.0
        )
    v = np.maximum(v, 1e-24)
    u = synth(y, v)
    r = u["REML"]
    var = v + r["tau2"]
    w = (1 / var) / (1 / var).sum() if shared is None else np.asarray(shared)
    assert np.all(w >= 0) and abs(w.sum() - 1) < 1e-10
    mu = w @ y
    scale = max(1.0, (w @ ((y - mu) ** 2)) / max(1.0e-30, (w * (1.0 - w)) @ var))
    se = np.sqrt(scale * ((w * w) @ var))
    h = se * cut(k - 1)
    o = dict(
        estimate=mu,
        lower=mu - h,
        upper=mu + h,
        k=k,
        valid=int(min(cnt)),
        se=se,
        p=2 * student.sf(abs(mu) / se, k - 1) if se else None,
        df=k - 1,
        tau2=r["tau2"],
        I2=r["I2"],
        hk_scale=scale,
    )
    for key, alt in [("HKSJ", r), ("DL", u["DL"])]:
        for name in ("estimate", "se", "p", "tau2", "scale"):
            o[key + "_" + name] = alt[name]
        o[key + "_lower"], o[key + "_upper"] = alt["ci95"]
    if k >= 4:
        width = cut(k - 2) * np.sqrt(r["tau2"] + se**2)
        o.update(PI_lower=mu - width, PI_upper=mu + width)
    return serial(o)


def weights_for(a):
    v = np.maximum(np.var(a[:, 1:], axis=1, ddof=1), 1.0e-24)
    tau = synth(a[:, 0], v)["REML"]["tau2"]
    w = 1 / (v + tau)
    return w / w.sum()
