"""Window-level empirical support, no resampling, causal estimation or individual output."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .three_wave_windows import SPECS, N, morbidity, ratio


def fit(X, y):
    X = np.asarray(X, float)
    assert np.isfinite(X).all()
    s = X.std(axis=0)
    use = s > 1e-8
    A = np.column_stack((np.ones(len(y)), (X[:, use] - X[:, use].mean(axis=0)) / s[use]))
    # Orthogonal basis of the design column space. Unpenalized likelihood.
    Q, s, _ = np.linalg.svd(A, full_matrices=False)
    Q = np.ascontiguousarray(Q[:, s > s.max() * 1.0e-10] * np.sqrt(len(y)))

    def fn(b):
        t = Q @ b
        return np.mean(np.logaddexp(0.0, t) - y * t), Q.T @ (expit(t) - y) / len(y)

    opt = minimize(
        fn, np.zeros(Q.shape[1]), method="BFGS", jac=True, options={"maxiter": 300, "gtol": 1.0e-9}
    )
    g = float(np.max(abs(opt.jac)))
    p = expit(Q @ opt.x)
    assert g < 1e-6 and np.isfinite(p).all() and abs(p.mean() - y.mean()) < 1e-6
    return p, g, int(Q.shape[1])


def design(c, v, w, j):
    mat = []

    def vec(k, name):
        return v[name].to_numpy(float)[w["i" + str(k)].to_numpy(int)]

    def add(a, cat=False):
        ok = np.isfinite(a)
        if not ok.all():
            mat.append((~ok).astype(float))
        if not ok.any():
            return
        if cat:
            for x in np.unique(a[ok])[1:]:
                mat.append((a == x).astype(float))
        else:
            mat.append(np.where(ok, a, np.mean(a[ok])))

    for key in ["age", "sex", "edu", "dxcat", *morbidity(c)]:
        add(vec(j, key), key in ("edu", "dxcat"))
    for k in range(j + 1):
        for key in ["f", "cog_positive"]:
            add(vec(k, key))
        if k < j:
            add(vec(k, "psy"))
            add(vec(k, "score"))
    return np.column_stack(mat)


def distribution(c, v, w, j, logistic=True):
    pfx = "t" + str(j) + "_"
    r = {}

    def put(k, x):
        if k.startswith(("n_", "rate_")):
            a, b = k.split("_", 1)
            r[a + "_" + pfx + b] = x
        else:
            r[pfx + k] = x

    e = w.loc[w["i" + str(j)] >= 0]
    ix = e["i" + str(j)].to_numpy(int)
    score = v.score.to_numpy()[ix]
    ok = np.isfinite(score)
    e = e.loc[ok]
    s = score[ok]
    n = len(s)
    put("n_score", N(n))
    put("n_at_visit", N(len(ix)))
    if e.pid.nunique() < 10:
        put("logistic_status", "no_risk_set_or_suppressed")
        return r
    _, cap, cut, _ = SPECS[c]
    low = (s < cut).astype(float)
    assert (low == 1 - v.psy.to_numpy()[ix[ok]]).all()
    sd = s.std(ddof=1)
    put("score_mean", s.mean())
    put("score_sd", sd)
    for q, x in zip(("q25", "median", "q75"), np.quantile(s, [0.25, 0.5, 0.75])):
        put("score_" + q, x)
    put("score_iqr", np.quantile(s, 0.75) - np.quantile(s, 0.25))

    def event(name, mask):
        a = int(mask.sum())
        people = e.pid.to_numpy()
        ok = np.unique(people[mask]).size >= 10
        other = np.unique(people[~mask]).size >= 10
        put("n_" + name, N(a) if ok else "<10")
        put(
            "rate_" + name,
            ratio(a, n) if ok and other else ("<10 valid" if not ok else "<10 complement"),
        )

    event("floor", s == 0)
    event("ceiling", s == cap)
    event("positive", s >= cut)
    event("score_above_cut", s > cut)
    put("score_integer_grid", bool(np.allclose(s, np.round(s), atol=1.0e-8, rtol=0)))
    values, counts = np.unique(s, return_counts=True)
    support = np.asarray(
        [
            x
            for x in values[counts >= 10]
            if e.pid.to_numpy()[s == x].size >= 10
            and np.unique(e.pid.to_numpy()[s == x]).size >= 10
        ]
    )
    for name, delta in [
        ("excess25", 0.25 * np.maximum(s - cut, 0.0)),
        ("half_sd", np.minimum(s, 0.5 * sd)),
    ]:
        new = s - delta
        active = delta > 1.0e-10
        aligned = np.isin(np.round(new, 8), np.round(support, 8))
        event(name + "_changed", active)
        event(name + "_changed_and_supported", active & aligned)
        put(
            name + "_support_among_changed",
            ratio(int((active & aligned).sum()), int(active.sum()))
            if np.unique(e.pid.to_numpy()[active & aligned]).size >= 10
            else "<10 valid",
        )
        put(name + "_mean_reduction", delta.mean())
    if not logistic:
        return r
    if min(low.sum(), n - low.sum()) < 10:
        put("logistic_status", "insufficient_outcome_support")
        return r
    X = design(c, v, e, j)
    p, grad, rank = fit(X, low)
    put("logistic_status", "converged")
    put("logistic_rank", rank)
    put("max_abs_score_gradient", grad)
    put("n_fit", N(n))
    put("p_mean", float(p.mean()))
    for k, t in zip([1, 5, 50, 95, 99], np.percentile(p, [1, 5, 50, 95, 99])):
        put("p" + str(k).zfill(2), float(t))
    event("p_lt002", p < 0.02)
    event("p_gt098", p > 0.98)
    extreme = (p < 0.02) | (p > 0.98)
    event("p_extreme", extreme)
    put("extreme_fraction_upper_exclusive", 10.0 / n if extreme.sum() < 10 else None)
    for delta, k in [(1.25, "125"), (1.50, "150")]:
        den = 1 + (delta - 1) * p
        shift = delta * p / den
        wt = np.where(low == 1, delta, 1.0) / den
        assert (wt <= delta + 1e-10).all() and (wt >= 1 / delta - 1e-10).all()
        put("ipsi_" + k + "_p_mean", shift.mean())
        put("ipsi_" + k + "_mean_increase", np.mean(shift - p))
        put("ipsi_" + k + "_one_step_weight_p99", np.quantile(wt, 0.99))
    return r


def summarize(c, v, w, scope, length):
    fields, maximum, cut, _ = SPECS[c]
    assert length in [3, 4]
    row = dict(
        cohort=c,
        scope=scope,
        window=length,
        score_field=fields,
        scale_max=maximum,
        positive_at=cut,
        n_windows=N(len(w)),
        n_people=N(w.pid.nunique()),
        calendar="structural_no_four_wave_block" if c == "mhas" and length == 4 else "eligible",
    )
    row.update(distribution(c, v, w, 1))
    row.update(distribution(c, v, w, 2, length == 4))
    return row
