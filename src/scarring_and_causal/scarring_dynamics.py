"""Symptom-transition models with paired household resampling.

The first evaluation in every draw array is the point estimate. The remaining
rows are ordered by household draw within cohort. The eight midpoint intervals
advance age while holding the initial functional burden fixed.
"""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from src.config import BOOTSTRAP_REPS
from src.harmonization.runtime_utils import dump, error, load, seed, serial
from src.stochastic_dynamics.ode_model import precondition, weights

from .paths import OUT, WORK
from .three_wave_windows import GROUPS, make, morbidity, prepare

LAMBDA = 0.05
NBOOT = BOOTSTRAP_REPS
COMP = [(2, 3), (1, 0), (2, 0)]
LABELS = ["concurrent", "lag_adjusted", "item_history", "item_history_ipcw"]
O_NAMES = ["D70", "R70", "v70"]
H_NAMES = ["D_new", "D_relapse", "R_acute", "R_chronic"]
KEYS = ["hrs", "elsa", "elsa6", "share", "charls", "mhas"]


def normalize(c, w, v):
    one = v.iloc[w.i1]
    zero = v.iloc[w.i0]
    group = pd.Categorical(w.group, categories=GROUPS).codes
    assert np.all(group >= 0)
    controls = {}

    def add(label, col, code=None):
        vals = (col.eq(code) if code is not None else col).to_numpy(float)
        if np.any(np.isfinite(vals)) and np.nanstd(vals) > 1.0e-10:
            if np.any(~np.isfinite(vals)):
                vals = np.where(np.isfinite(vals), vals, np.nanmean(vals))
            controls[label] = vals

    add("male", one.sex)
    add("sex_na", one.sex.isna())
    add("edu_low", one.edu, 1)
    add("edu_na", one.edu.isna())
    add("three", one.dxcat, 3)
    add("four_plus", one.dxcat, 4)
    add("dx_unknown", one.dxcat.isna())
    for name in morbidity(c):
        add(name, one[name])
    add("cog1", one.cog_positive, 1)
    add("cog1_na", one.cog_positive.isna())
    p = len(controls)
    add("f0", (zero.f - 0.2) * 4.0)
    add("cog0", zero.cog_positive, 1)
    add("cog0_na", zero.cog_positive.isna())
    A = (one.age.to_numpy() - 70.0) / 10.0
    F = (one.f.to_numpy() - 0.2) * 4.0
    X = np.column_stack(list(controls.values()))
    X -= X.mean(0)
    return group, A, F, np.ascontiguousarray(X), list(controls), p


def make_inputs(key):
    c = "elsa" if key == "elsa6" else key
    v, I, Y, death, o = prepare(c)
    w, *_ = make(c, v, death, o, 3, 6 if key == "elsa6" else None)
    n = int(v.cluster.max() + 1)
    cluster = v.cluster.to_numpy(int)[w.i1]
    group, A, F, X, labels, p = normalize(c, w, v)
    valid = w.valid2.to_numpy()
    a, b, e = [Y[w["i" + str(j)].to_numpy()[valid]] for j in range(3)]
    items = [((b == s) & (e == t)) for s, t in [(0, 0), (0, 1), (1, 1), (1, 0)]]

    def counts(ok):
        return np.column_stack([(x & ok).sum(1) for x in items])

    mats = [counts(True), counts(a == 0), counts(a == 1)]
    assert np.all(mats[0] >= mats[1] + mats[2])
    risk = np.flatnonzero(~w.dead.to_numpy())
    ret_design = np.column_stack(
        [
            np.ones(len(w)),
            np.eye(4)[group, 1:],
            A,
            A * A,
            F,
            X,
            pd.get_dummies(w.w1, drop_first=True).to_numpy(float),
        ]
    )[risk]
    return (
        c,
        n,
        cluster,
        group,
        A,
        F,
        X,
        labels,
        p,
        valid,
        w.dt12.to_numpy()[valid],
        mats,
        ret_design,
        risk,
    )


class ODE:
    def __init__(self, inputs, layer, dtype):
        c, n, cluster, group, A, F, X, labels, p, valid, dt, mats, _, _ = inputs
        size = p if layer == 0 else X.shape[1]
        self.X = x = np.ascontiguousarray(X[:, :size])
        self.labels = labels[:size]
        z = mats[dtype]
        use = z.sum(1) > 0
        self.ix = np.where(valid)[0][use]
        self.mat = np.ascontiguousarray(
            np.column_stack([group[valid], A[valid], F[valid], dt, z, x[valid]])[use], dtype=float
        )
        self.p = 12 + size
        assert self.mat.shape[1] == self.p - 4 and np.isfinite(self.mat).all()
        self.norm = len(self.ix)
        self.penalty = np.tile(np.r_[np.zeros(12), np.full(size, LAMBDA)], 2)
        # Subject-level coefficients are separated by symptom group.
        self.group = self.mat[:, 0].astype(int)
        self.age = self.mat[:, 1]
        self.burden = self.mat[:, 2]
        self.h = self.mat[:, 3] / 8.0
        self.design = np.ascontiguousarray(self.mat[:, 8:])
        self.w = np.ones(self.norm)

    def set(self, freq):
        self.w = np.ascontiguousarray(freq[self.ix], dtype=float)

    def __call__(self, b):
        """Scaled penalized likelihood with the exact two-state transition score.

        P is onset given no initial difficulty and Q is recovery given an
        initial difficulty. Their derivatives track the two log intercepts
        and two age slopes, including age drift within the interval.
        """
        b = np.asarray(b, dtype=float)
        assert b.shape == (2 * self.p,)
        group = self.group
        active = self.w > 0
        age, burden, h = self.age, self.burden, self.h
        coeff = b.reshape(2, self.p)
        slopes = coeff[:, 4:8][:, group]
        logs = (
            coeff[:, :4][:, group]
            + slopes * age
            + coeff[:, 8:12][:, group] * burden
            + coeff[:, 12:] @ self.design.T
        )
        increments = slopes * (h * 0.1)
        if np.any(np.abs(logs[:, active]) > 55) or np.any(np.abs(increments[:, active]) > 5):
            return 1.0e10 + b @ b, 2 * b
        # Censor zero-frequency rows before exponentiation.
        logs[:, ~active] = 0.0
        increments[:, ~active] = 0.0
        a, c = np.exp(logs + 0.5 * increments) * h
        di, ri = np.exp(increments)
        P, Q = np.zeros((2, self.norm))
        P0, P1, Q0, Q1, P2, P3, Q2, Q3 = np.zeros((8, self.norm))
        for k in range(8):
            drift = (k + 0.5) * h * 0.1
            total = a + c
            E = np.exp(-total)
            F = np.where(total < 1.0e-5, -np.expm1(-total), 1.0 - E) / total
            df = (E - F) / total
            x, y = a * df - E * P, c * df - E * Q
            ua, ub = (x + F) * a, x * c
            va, vb = y * a, (y + F) * c
            P0, P1, Q0, Q1 = P0 * E + ua, P1 * E + ub, Q0 * E + va, Q1 * E + vb
            P2, P3 = P2 * E + ua * drift, P3 * E + ub * drift
            Q2, Q3 = Q2 * E + va * drift, Q3 * E + vb * drift
            P, Q = P * E + a * F, Q * E + c * F
            a *= di
            c *= ri

        if np.any((P <= 0) | (P >= 1) | (Q <= 0) | (Q >= 1)):
            return 1.0e10 + b @ b, 2 * b
        n00, n01, n11, n10 = self.mat[:, 4:8].T
        L = self.w * (n01 / P - n00 / (1.0 - P))
        M = self.w * (n10 / Q - n11 / (1.0 - Q))
        ll = self.w @ (
            n00 * np.log(1.0 - P) + n01 * np.log(P) + n11 * np.log(1.0 - Q) + n10 * np.log(Q)
        )
        score = np.empty_like(coeff)
        for row, dg, shift in (
            (0, L * P0 + M * Q0, L * P2 + M * Q2),
            (1, L * P1 + M * Q1, L * P3 + M * Q3),
        ):
            score[row, :4] = np.bincount(group, weights=dg, minlength=4)
            score[row, 4:8] = np.bincount(group, weights=age * dg + shift, minlength=4)
            score[row, 8:12] = np.bincount(group, weights=burden * dg, minlength=4)
            score[row, 12:] = dg @ self.design
        if not np.isfinite(ll) or ll > 1.0e40:
            return 1.0e10 + b @ b, 2 * b
        pen = self.penalty * b
        return (-ll + 0.5 * pen @ b) / self.norm, (pen - score.ravel()) / self.norm

    def validate(self, b):
        x = b + np.linspace(-0.03, 0.04, len(b))
        h = 1.5e-4
        g = np.array(
            [
                (self(x - 2 * e)[0] - 8 * self(x - e)[0] + 8 * self(x + e)[0] - self(x + 2 * e)[0])
                / (12 * h)
                for e in np.eye(len(x)) * h
            ]
        )
        return float(max(abs(g - self(x)[1])))

    def standardize(self, b, freq):
        b = b.reshape(2, -1)
        base = np.exp(b[:, 12:] @ self.X.T) @ freq / freq.sum()
        y = np.exp(b[:, :4]).T * base
        return np.column_stack([y, 0.8 * y[:, 0] - 0.2 * y[:, 1]])

    def init(self, kind):
        ld, lr = [(-3.0, -1.5), (-3.3, -1.15), (-1.8, -2.0)][kind]
        return np.r_[
            np.full(4, ld),
            np.full(4, 0.25),
            np.full(4, 0.5),
            np.zeros(self.p - 12),
            np.full(4, lr),
            np.full(4, -0.25),
            np.full(4, -0.25),
            np.zeros(self.p - 12),
        ]


class Retention:
    def __init__(self, d):
        _, _, _, group, _, _, _, _, _, valid, _, _, X, self.risk = d
        self.X = np.ascontiguousarray(X)
        self.y = valid[self.risk].astype(float)
        self.ok = self.y > 0
        self.gr = group[self.risk]
        self.len = len(valid)
        self.w = np.ones(len(X))
        self.pen = np.r_[0.0, np.full(X.shape[1] - 1, LAMBDA)]
        self.norm = len(X)

    def set(self, freq):
        self.w = freq[self.risk]

    def __call__(self, b):
        eta = self.X @ b
        pr = expit(eta)
        score = (self.w * (pr - self.y)) @ self.X
        ll = (np.logaddexp(0.0, eta) - self.y * eta) @ self.w
        return (ll + 0.5 * (b * self.pen) @ b) / self.norm, (score + b * self.pen) / self.norm

    def apply(self, b, freq):
        nc = np.bincount(self.gr, weights=self.w, minlength=4)
        old = np.bincount(self.gr, weights=self.w * self.y, minlength=4) / nc
        den = expit(self.X @ b)
        ipcw = old[self.gr[self.ok]] / np.maximum(1.0e-12, den[self.ok])
        wt = self.w[self.ok]
        lower, upper = np.quantile(np.repeat(ipcw, wt.astype(int)), [0.01, 0.99])
        ipcw = np.clip(ipcw, lower, upper)
        assert np.isfinite(ipcw).all() and ipcw.min() > 0
        out = freq.copy()
        out[self.risk[self.ok]] *= ipcw
        # Effective sample size accounts for multiplicity in the resample.
        ess = (ipcw @ wt) ** 2 / ((ipcw**2) @ wt)
        return out, [ess, lower, upper]


def point(o, x):
    z = minimize(o, x, method="BFGS", jac=True, options=dict(gtol=2.0e-9, maxiter=350))
    b = z.x
    for j in range(5):
        H = precondition(o, b)
        f, g = o(b)
        if np.max(abs(g)) < 1.0e-8:
            break
        d = H @ g
        if o(b - d)[0] > f + 1.0e-10:
            break
        b = b - d
    jac = max(abs(o(b)[1]))
    assert np.all(np.isfinite(b)) and jac < 1.0e-7
    h = precondition(o, b)
    return b, h, float(jac)


def refit(o, b, h):
    # Fully optimize the resampled criterion, warm-started at the original optimum.
    f, g = o(b)
    I = h
    for j in range(45):
        jac = max(abs(g))
        if jac < 7.0e-8:
            return b, float(jac), j
        d = -I @ g
        dg = d @ g
        step = 1.0
        while step >= 1.0e-6:
            x = b + step * d
            y, q = o(x)
            if np.isfinite(y) and y <= f + 1.0e-4 * step * dg + 1.0e-13:
                break
            step *= 0.5
        if step < 1.0e-6:
            break
        s = x - b
        v = q - g
        u = v @ s
        if u > 1.0e-16:
            hq = I @ v
            a = (1.0 + v @ hq / u) * s - hq
            I = I + (np.outer(a, s) - np.outer(s, hq)) / u
        b = x
        f = y
        g = q
    z = minimize(o, b, method="BFGS", jac=True, options=dict(gtol=5.0e-8, maxiter=180, hess_inv0=h))
    gmax = max(abs(z.jac))
    if not gmax < 1.0e-7:
        b, H, gmax = point(o, z.x)
        return b, gmax, j + z.nit + 1
    return z.x, float(gmax), j + z.nit + 1


def empirical(d, freq):
    ww = freq[d[9]]
    z = []
    for m in d[11][1:]:
        a, b, c, f = ww @ m
        z.extend([b / (a + b), f / (c + f)])
    return z


def fit_block(d, layer, kind, boot, ip=None, start=None):
    o = ODE(d, layer, kind)
    if ip is not None:
        o.set(ip[0])
    b, H, gmax = point(o, o.init(kind) if start is None else start)
    err = o.validate(b)
    assert err < 1.0e-8
    n = len(boot)
    coeff = np.empty((n, len(b)))
    coeff[0] = b
    qa = dict(
        point_gradient=gmax,
        gradient_error=err,
        bootstrap_max_gradient=0.0,
        max_steps=0,
        requested=n - 1,
        completed=0,
        coefficients_per_process=o.p,
        controls=o.labels,
    )
    for j in range(1, n):
        o.set(boot[j] if ip is None else ip[j])
        coeff[j], g, k = refit(o, b, H)
        qa["bootstrap_max_gradient"] = max(qa["bootstrap_max_gradient"], g)
        qa["max_steps"] = max(qa["max_steps"], k)
        qa["completed"] += 1
    y = np.empty((n, 4, 3))
    for start in range(0, n, 25):
        e = slice(start, start + 25)
        u = coeff[e].reshape(-1, 2, o.p)
        vals = np.exp(u[:, :, 12:].reshape(-1, o.p - 12) @ o.X.T).reshape(-1, 2, len(o.X))
        mean = np.einsum("nij,nj->ni", vals, boot[e]) / boot[e].sum(1)[:, None]
        pred = np.exp(u[:, :, :4]) * mean[:, :, None]
        y[e, :, :2] = pred.transpose(0, 2, 1)
        y[e, :, 2] = 0.8 * y[e, :, 0] - 0.2 * y[e, :, 1]
    err = max(abs(o.standardize(coeff[0], boot[0]) - y[0]).ravel())
    assert err < 1.0e-9
    assert np.all(np.isfinite(y))
    qa["rate_average_error"] = float(err)
    return y, coeff, qa


def run_one(key, B=NBOOT):
    then = time.time()
    d = make_inputs(key)
    c, n, cluster = d[:3]
    boot = np.ones((B + 1, len(cluster)))
    for j in range(1, B + 1):
        boot[j] = weights(seed(c), j - 1, n)[cluster]
    qa = {}
    out = {}
    out["empirical"] = np.array([empirical(d, freq) for freq in boot])
    ret = Retention(d)
    b, H, jac = point(ret, np.zeros(ret.X.shape[1]))
    ip = np.zeros_like(boot)
    out["retention_beta"] = np.zeros((B + 1, len(b)))
    out["retention_beta"][0] = b
    out["retention_stats"] = np.zeros((B + 1, 3))
    qa["retention"] = dict(point_gradient=jac, bootstrap_max_gradient=0.0, requested=B, completed=0)
    for j, freq in enumerate(boot):
        ret.set(freq)
        if j:
            coef, g, _ = refit(ret, b, H)
            qa["retention"]["bootstrap_max_gradient"] = max(
                qa["retention"]["bootstrap_max_gradient"], g
            )
            qa["retention"]["completed"] += 1
            out["retention_beta"][j] = coef
        ip[j], out["retention_stats"][j] = ret.apply(out["retention_beta"][j], freq)
    print(key, "retention", round(time.time() - then, 1), flush=True)
    for layer, kind, name in [
        (0, 0, "a"),
        (1, 0, "b"),
        (1, 1, "c_prior0"),
        (1, 2, "c_prior1"),
        (1, 1, "c_ipcw_prior0"),
        (1, 2, "c_ipcw_prior1"),
    ]:
        use_ip = "ipcw" in name
        x = out[name.replace("ipcw_", "") + "_beta"][0] if use_ip else None
        y, bs, q = fit_block(d, layer, kind, boot, ip if use_ip else None, start=x)
        qa[name] = q
        out[name + "_beta"] = bs
        out[name + "_margin"] = y
        print(
            key,
            name,
            "maxG",
            format(q["bootstrap_max_gradient"], ".2e"),
            "elapsed",
            round(time.time() - then, 1),
            flush=True,
        )
    out["b_minus_a"] = out["b_margin"] - out["a_margin"]
    assert all(np.isfinite(x).all() for x in out.values())
    if B == NBOOT:
        np.savez_compressed(OUT / "draws" / ("ode_" + key + ".npz"), **out)
        dump(WORK / ("ode_" + key + ".json"), qa)
    return True


def safe_run(key):
    try:
        return run_one(key)
    except BaseException as e:
        print(key, "interrupted", flush=True)
        error(e)
        return False


def execute(names=KEYS):
    with ProcessPoolExecutor(max_workers=min(6, len(names))) as pool:
        scores = list(pool.map(safe_run, names))
    assert all(scores)


RAW = [
    "rate_stable_healthy_incident",
    "rate_new_recovered",
    "rate_just_recovered_recurrent",
    "rate_persistent_recovered",
]


def values(key):
    result = {}
    with np.load(OUT / "draws" / ("ode_" + key + ".npz"), allow_pickle=False) as obj:
        ars = {name: obj[name] for name in obj.files}
    for a in ars.values():
        assert a.shape[0] == NBOOT + 1 and a.dtype.kind == "f" and np.isfinite(a).all()
    for metric, arr in zip(RAW, ars["empirical"].T):
        result["empirical", "All", metric] = arr
    for model, mode in zip(LABELS, ["a", "b", "c", "c_ipcw"]):
        history = mode.startswith("c")
        if history:
            z0 = ars[mode + "_prior0_margin"]
            z1 = ars[mode + "_prior1_margin"]
            z = np.stack([z0[:, :, 0], z1[:, :, 0], z0[:, :, 1], z1[:, :, 1]], axis=-1)
        else:
            z = ars[mode + "_margin"]
            assert np.max(abs(z[:, :, 2] - 0.8 * z[:, :, 0] + 0.2 * z[:, :, 1])) < 1.0e-10
        for j, metric in enumerate(H_NAMES if history else O_NAMES):
            for i, g in enumerate(GROUPS):
                result[model, g, metric] = z[:, i, j]
            for a, b in COMP:
                contrast = GROUPS[a] + "-" + GROUPS[b]
                result[model, contrast, metric] = z[:, a, j] - z[:, b, j]
                if model == "lag_adjusted":
                    result["lag_minus_concurrent", contrast, metric] = (
                        result[model, contrast, metric] - result["concurrent", contrast, metric]
                    )
    q = load(WORK / ("ode_" + key + ".json"))
    q["retention"].update(
        dict(
            point_ess=ars["retention_stats"][0, 0],
            point_limits=ars["retention_stats"][0, 1:],
            lowest_bootstrap_ess=ars["retention_stats"][1:, 0].min(),
            max_bootstrap_weight=ars["retention_stats"][1:, 2].max(),
        )
    )
    return result, q, {k: tuple(x.shape) for k, x in ars.items()}


def collect():
    from .pooling import infer

    result = {}
    qa = {}
    arrays = {}
    for key in KEYS:
        result[key], qa[key], arrays[key] = values(key)
    zero = load(WORK / "landmark_support.json")["history"]
    check = 0.0
    for key in KEYS:
        scope = "W1-9" if key == "elsa" else ("W1-6" if key == "elsa6" else "full")
        c = key.replace("elsa6", "elsa")
        original = [
            r
            for r in zero
            if r["cohort"] == c and r["scope"] == scope and r["window"] == 3 and r["group"] == "All"
        ]
        assert len(original) == 1
        for k in RAW:
            check = max(check, abs(original[0][k] - result[key]["empirical", "All", k][0]))
    assert check < 1.0e-12
    samples = {k: [k] for k in KEYS}
    samples["pooled"] = ["hrs", "elsa", "share", "charls", "mhas"]
    samples["pooled_elsa6"] = ["hrs", "elsa6", "share", "charls", "mhas"]
    rows = []
    for sample, series in samples.items():
        pooled = len(series) > 1

        def get(id):
            a = np.stack([result[k][id] for k in series])
            return a if pooled else a[0]

        for id in result[KEYS[0]]:
            model, contrast, metric = id
            raw = model == "empirical"
            y = get(id)
            r = infer(y)
            assert r["valid"] == NBOOT and r["estimate"] is not None
            row = dict(
                cohort=sample,
                model=model,
                contrast=contrast,
                metric=metric,
                category="empirical"
                if raw
                else ("margin" if contrast in GROUPS else "paired_difference"),
                units="observed_fraction" if raw else "per_year",
                **r,
            )
            if model == "lag_adjusted" and contrast not in GROUPS:
                orig = get(("concurrent", contrast, metric))
                ref = infer(orig)
                scale = ref["estimate"]
                row["retention_b_over_a"] = r["estimate"] / scale if abs(scale) > 1e-14 else None
                row["denominator_interval_includes_zero"] = bool(ref["lower"] <= 0 <= ref["upper"])
                if not pooled:
                    ratio = np.divide(
                        y[1:],
                        orig[1:],
                        out=np.full(NBOOT, np.nan),
                        where=np.abs(orig[1:]) > 1.0e-14,
                    )
                    if np.isfinite(ratio).all():
                        row["paired_ratio_percentile_lo"], row["paired_ratio_percentile_hi"] = (
                            np.percentile(ratio, [2.5, 97.5])
                        )
            rows.append(row)
    items = [e for trial in qa.values() for e in trial.values()]
    sizes = dict(
        specifications=len(items),
        ode_fits=len(items) - len(KEYS),
        retention_fits=len(KEYS),
        requested=sum(x["requested"] for x in items),
        completed=sum(x["completed"] for x in items),
        max_point_gradient=max(x["point_gradient"] for x in items),
        max_bootstrap_gradient=max(x["bootstrap_max_gradient"] for x in items),
        max_gradient_error=max(x.get("gradient_error", 0.0) for x in items),
        max_margin_error=max(x.get("rate_average_error", 0.0) for x in items),
        max_empirical_error=check,
    )
    assert (
        sizes["requested"] == sizes["completed"] == len(items) * NBOOT
        and sizes["max_gradient_error"] < 1.0e-8
    )
    meta = dict(
        summary=sizes,
        details=qa,
        arrays=arrays,
        groups=GROUPS,
        raw_order=RAW,
        pools=samples,
        engine="8 midpoint maps with continuous age drift at fixed origin f. Exact gradients for bidirectional item transitions. Conditional on a live endpoint with at least 12 evaluable items. item_history fits independent bidirectional hazards by t0 item state. No borrowing across history strata. Death never counts as a functional transition.",
        predictors="Saturated four-group intercepts, age centered at 70 per decade and f1 centered at 0.20 times 4 by group, then listed mean-centered covariates, each for D and R. Education low and unknown indicators. Group-specific standardization averages exponentiated rates over all eligible starts using the household frequencies. lag_adjusted and item_history also include f0 and cognition at t0. Unknown binary disease statuses use within-cohort means and an unresolved disease-count indicator when category bounds disagree. Constant terms omitted.",
        stabilization="Weak fixed ridge, 0.05 × sum of squared nuisance coefficients / 2 added to the total negative log likelihood for ill-conditioned or sparsely supported covariate patterns. No penalty on any group intercept, group-specific age or f1 slope. Retention logistic slopes use the same stabilization. Bootstrap refits all coefficients and retention weights.",
        retention="Among starts without confirmed death, valid t2 function ~ group + age + age squared + f1 + lag_adjusted controls + landmark wave. Stabilization uses group-specific observation rates divided by fitted probabilities and truncation to frequency-weighted 1st and 99th percentiles. Retention statistics stored as ESS, lower, upper. Weights apply only to transition estimation in item_history_ipcw.",
        retention_ratio="lag_adjusted adjusted difference divided by concurrent adjusted difference. Pooled fractions use paired-model point estimates from their respective REML analyses. Within-cohort percentile bands are descriptive, unstable if denominator CI crosses zero. lag_minus_concurrent rows give paired difference of adjusted contrasts with full inference.",
        archive="First dimension is one point estimate followed by exact household refits. Joint arrays share draw order within cohort. All margins in order D70, R70, v70. D_new and R_acute are conditional on t0=0. D_relapse and R_chronic are conditional on t0=1. Point intervals are per-cohort percentiles. Paired contrasts pooled independently.",
    )
    dump(WORK / "ode_qa.json", meta)
    pd.DataFrame(rows).to_csv(
        OUT / "tables" / "temporal_ode_and_persistence_history.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print("Window ODE verified", len(rows), sizes, flush=True)
    return serial(meta)
