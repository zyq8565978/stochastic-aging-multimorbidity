"""Same start, same visit and same endpoints. Independent forecasts use training parameters."""

import numpy as np
from src.harmonization.cohort_setup import CORE
from src.harmonization.runtime_utils import N, OUT, WORK, dump, load, seed
from src.stochastic_dynamics.tipping_boundaries import predict, rnd
from src.stochastic_dynamics.calibration_validation import score, agebin, prob
from src.stochastic_dynamics import extensions
from src.stochastic_dynamics import mixed
from src.stochastic_dynamics import curves
from src.stochastic_dynamics import tagged
from scipy.stats import binom
from functools import lru_cache
from math import ceil
from scipy.special import comb


@lru_cache(None)
def base_train(c):
    z = load(OUT / "dynamics.json")["cohorts"][c]
    return z["train"]["ode"], z["validation"]["split"]


def pairs(c, tabs, kind, h):
    d, v, Y = tabs["func"]
    dk, _, X = tabs[kind]
    s = d[d.test & d.index.isin(dk.index)].copy()
    assert (
        len(v) == X.shape[0]
        and dk.loc[s.index, "test"].all()
        and s.state_train.equals(dk.loc[s.index, "state_train"])
    )
    s["fx"] = dk.loc[s.index, "f"]
    i = s.index.to_numpy()
    pid = v.pid.to_numpy()
    w = v.wave.to_numpy()
    t = v.date.to_numpy()
    best = np.full(len(i), np.inf)
    target = np.full(len(i), -1, int)
    for k in range(1, int(w.max() - w.min()) + 1):
        j = np.minimum(i + k, len(v) - 1)
        ok = (pid[i] == pid[j]) & (w[i] < w[j])
        if c in ("mhas", "share"):
            ok &= ~((w[i] <= 2) & (w[j] > 2))
        dt = np.round((t[j] - t[i]) * 12) / 12
        ok &= (
            (dt >= h - 1) & ((dt < h + 1) | ((h == 6) & (dt <= 7))) & (abs(dt - h) < best - 1.0e-8)
        )
        a = np.flatnonzero(ok)
        for mat in [Y] if kind == "func" else [Y, X]:
            a = a[
                (np.isfinite(mat[i[a]]) & np.isfinite(mat[j[a]])).sum(1) >= ceil(0.8 * mat.shape[1])
            ]
        best[a] = abs(dt[a] - h)
        target[a] = j[a]
    use = target >= 0
    i = i[use]
    j = target[use]
    s = s.loc[use].copy()
    assert np.all(pid[i] == pid[j]) and np.all(v.test.to_numpy()[j])
    s["dt"] = np.round((t[j] - t[i]) * 12) / 12
    s["agebin"] = agebin(s.age)
    if kind == "full":
        assert np.all((w[j] <= 15) & (w[i] >= 6)) if c == "hrs" else np.all(w[j] <= 8)
    s["exposure"] = s.surv.to_numpy(float)
    if c == "elsa":
        cutoff = np.nanmedian(t[(w == 6) & ~v.test.to_numpy()])
        crossing = (w[i] < 6) & (w[j] > 6)
        s.loc[crossing, "exposure"] = np.clip(
            (cutoff - t[i[crossing]]) / s.dt.to_numpy()[crossing], 0, 1
        )
    mats = []
    for mat in [Y, X]:
        a = s.copy()
        for x, y in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            a[f"n{x}{y}"] = ((mat[i] == x) & (mat[j] == y)).sum(1)
        a["n0"] = a.n00 + a.n01
        a["n1"] = a.n10 + a.n11
        a["m"] = a.n0 + a.n1
        a["end"] = (a.n11 + a.n01) / a.m
        a["endall"] = np.nanmean(mat[j], axis=1)
        a["complete"] = a.m == mat.shape[1]
        mats.append(a)
    return mats


def moments(s, p, q, w=None):
    a, b = s.n0.to_numpy(), s.n1.to_numpy()
    if w is None:
        w = np.array([1.0])
        p = p[None, :]
        q = q[None, :]
    m = a + b
    mu = (a * p + b * (1 - q)) / m
    var = (a * p * (1 - p) + b * q * (1 - q)) / m**2
    # Coefficients of the product PGF below the threshold.
    rmax = int(np.max((m - 1) // 5))

    def pm(n, u):
        u = np.clip(u, 1.0e-13, 1.0 - 1.0e-13)
        return [comb(n, j) * u**j * (1 - u) ** np.maximum(0, n - j) for j in range(rmax + 1)]

    l = pm(a, p)
    r = pm(b, 1 - q)
    zero = l[0] * r[0]
    low = zero.copy()
    for i in range(1, rmax + 1):
        low += sum(l[k] * r[i - k] for k in range(i + 1)) * (5 * i < m)
    return dict(
        mean=w @ mu,
        variance=w @ (var + mu * mu) - (w @ mu) ** 2,
        zero=w @ zero,
        tail=np.clip(1 - w @ low, 0, 1),
        p01=w @ p,
        p10=w @ q,
    )


def forecast(c, s, k, b, N):
    a, t = s.age.to_numpy(), s.dt.to_numpy()
    f = s.fx.to_numpy()
    b = np.asarray(b, float)
    if k == "master_equation":
        on = s.exposure.to_numpy(float)
        p, q = tagged.forecast(b, f, a, t, on, N)
        pm = predict(b, f, a, t, on, N)
        x = np.arange(N + 1) / N
        mu = pm @ x
        assert np.max(abs(mu - (1 - rnd(f, N) / N) * p - (rnd(f, N) / N) * (1 - q))) < 1.0e-8
        return dict(
            mean=mu,
            variance=pm @ (x * x) - mu * mu,
            zero=pm[:, 0],
            tail=pm[:, x >= 0.2].sum(1),
            p01=p,
            p10=q,
            pm=pm,
        )
    if k == "nonlinear_feedback":
        return moments(s, *curves.prob(np.asarray(b), f, a, t))
    if k.startswith("heterogeneity_frailty"):
        return moments(s, *mixed.nodes(b, f, a, t))
    p, q, _ = prob(b, "ode", f, a, t)
    return moments(s, p, q)


def safe_skill(s, pred):
    a, b = score(s, pred["p01"], "0"), score(s, pred["p10"], "1")
    r = {}
    for e, v in [("damage", a), ("repair", b)]:
        for t in ["log_loss", "brier", "rmse", "rate_rmse", "observed", "predicted"]:
            r[e + "_" + t] = v.get(t)
        r[e + "_error"] = v["predicted"] - v["observed"] if v.get("predicted") is not None else None
    for u, v in [("loss", "log_loss"), ("brier", "brier")]:
        r[u] = (
            np.average([a[v], b[v]], weights=[a["at_risk"], b["at_risk"]])
            if v in a and v in b
            else None
        )
    r["rmse"] = np.sqrt(r["brier"]) if r["brier"] is not None else None
    out = {q: [] for q in ["mean", "variance", "zero", "tail", "net"]}
    for tag, x in s.groupby("agebin"):
        i = s.agebin.to_numpy() == tag
        n = x.pid.nunique()
        if min(n, x.cluster.nunique()) < 10:
            continue
        f = x.end.to_numpy()
        y = pred["mean"][i]
        if x.loc[f > 0, "pid"].nunique() < 10:
            continue
        out["mean"].append((n, f.mean(), y.mean()))
        out["variance"].append((n, f.var(), pred["variance"][i].mean() + y.var()))
        start = x.n1.to_numpy() / x.m.to_numpy()
        out["net"].append((n, (f - start).mean(), (y - start).mean()))
        for name, ix in [("zero", f == 0), ("tail", f >= 0.2)]:
            if min(x.loc[ix, "pid"].nunique(), x.loc[~ix, "pid"].nunique()) >= 10:
                out[name].append((n, ix.mean(), pred[name][i].mean()))
    for name, arr in out.items():
        if arr:
            w, y, u = np.asarray(arr).T
            r[name + "_rmse"] = np.sqrt(np.average((u - y) ** 2, weights=w))
            r[name + "_observed"] = np.average(y, weights=w)
            r[name + "_predicted"] = np.average(u, weights=w)
            r[name + "_bias"] = np.average(u - y, weights=w)
        else:
            for k in ("rmse", "observed", "predicted", "bias"):
                r[name + "_" + k] = None
    return r


def countloss(s, pr, base, N):
    # Compare on the same mapped count support for both likelihoods.
    j = rnd(s.endall, N)
    u = rnd(s.f, N)
    k = np.arange(N + 1)
    a = binom.pmf(k[None, :], (N - u)[:, None], base["p01"][:, None])
    b = binom.pmf(k[None, :], u[:, None], 1 - base["p10"][:, None])
    p = np.array([np.convolve(x, y)[: N + 1] for x, y in zip(a, b)])
    out = {}
    for key, y in [("base_", p), ("", pr["pm"])]:
        val = y[np.arange(len(j)), j]
        out[key + "count_loss"] = -np.log(np.maximum(val, 1e-200)).mean()
        out[key + "count_brier"] = (1 - 2 * val + np.sum(y * y, axis=1)).mean()
    return out


def verdict(r):
    keys = [
        "damage_log_loss",
        "repair_log_loss",
        "damage_brier",
        "repair_brier",
        "mean_rmse",
        "tail_rmse",
    ]
    if r["horizon"] == 6:
        keys += ["repair_error"]
    missing = [k for k in keys if r.get(k) is None or r.get("base_" + k) is None]
    worse = [k for k in keys if k not in missing and abs(r[k]) > abs(r["base_" + k]) + 1.0e-12]
    return dict(
        passed=False if worse else None if missing else True,
        worse=",".join(worse),
        missing=",".join(missing),
    )


def run(c, first=False):
    tabs = extensions.panels(c)
    d, v, Y = tabs["func"]
    N0 = Y.shape[1]
    old, split = base_train(c)
    expected = np.random.default_rng(seed(c) + 4117).permutation(int(v.cluster.max() + 1))[
        : split["test_households"]
    ]
    assert (
        np.array_equal(v.test.to_numpy(), v.cluster.isin(expected).to_numpy())
        and split["seed"] == seed(c) + 4117
    )
    e = load(WORK / f"{c}_extensions.json")["train"]
    rr = load(WORK / f"{c}_mixed.json")
    f2 = load(WORK / f"{c}_nonlinear.json")
    records = []
    experiments = {}
    for kind, models in e.items():
        for g, b in models.items():
            t = (
                "index_full"
                if kind == "full"
                else "heterogeneity_education_" + kind
                if g.endswith(("_L", "_MH"))
                else "index_extended"
            )
            experiments[kind, t, g] = b
    for g, j in rr.items():
        for k, z in j.items():
            experiments["func", "heterogeneity_frailty_" + k, g] = z["train"]
    for g, z in f2.items():
        experiments["func", "nonlinear_feedback", g] = z["train_beta"]
    if not first:
        for g in ["overall"] + CORE:
            z = load(WORK / f"{c}_master.json")[g]
            experiments["func", "master_equation", g] = z["train"]["parameter"]
    for h in (2, 4, 6):
        for kind in tabs:
            s0, sx = pairs(c, tabs, kind, h)
            for (vkind, t, g), b in experiments.items():
                if vkind != kind:
                    continue
                key = g.rsplit("_", 1)[0] if t.startswith("heterogeneity_education") else g
                use = (
                    np.ones(len(s0), bool)
                    if key == "overall"
                    else s0.state_train.eq(key).to_numpy()
                )
                if g.endswith("_L"):
                    use &= s0.edu.eq(1).to_numpy()
                if g.endswith("_MH"):
                    use &= s0.edu.isin([2, 3]).to_numpy()
                s, x = s0.loc[use], sx.loc[use]
                row = dict(
                    cohort=c,
                    experiment=t,
                    group=g,
                    horizon=h,
                    people=N(s.pid.nunique()),
                    households=N(s.cluster.nunique()),
                    visits=N(len(s)),
                    reference=key,
                )
                if b is not None and min(s.pid.nunique(), s.cluster.nunique()) >= 10:
                    ref = moments(s, *prob(old[key], "ode", s.f, s.age, s.dt)[:2])
                    pr = forecast(c, s, t, b, N0)
                    row.update(safe_skill(s, pr))
                    row.update({"base_" + k: j for k, j in safe_skill(s, ref).items()})
                    if t == "master_equation":
                        row.update(countloss(s, pr, ref, N0))
                        # The count distribution lives on 0..N in BOTH models.
                        # Directional item scores above keep the actual matched item pairs.
                        mapped = s.copy()
                        mapped["n1"] = rnd(s.f, N0)
                        mapped["n0"] = N0 - mapped.n1
                        mapped["m"] = N0
                        mapped["end"] = rnd(s.endall, N0) / N0
                        alt = moments(mapped, ref["p01"], ref["p10"])
                        for label, vals in [("", pr), ("base_", alt)]:
                            tab = safe_skill(mapped, vals)
                            row.update(
                                {
                                    label + k: y
                                    for k, y in tab.items()
                                    if k.startswith(
                                        ("mean_", "variance_", "zero_", "tail_", "net_")
                                    )
                                }
                            )
                        ix = s.complete.to_numpy()
                        if min(s.loc[ix, "pid"].nunique(), s.loc[ix, "cluster"].nunique()) >= 10:
                            for label, a in [("complete_", pr), ("complete_base_", ref)]:
                                row.update(
                                    {
                                        label + k: j
                                        for k, j in safe_skill(
                                            s.loc[ix], {key: q[ix] for key, q in a.items()}
                                        ).items()
                                    }
                                )
                    if kind != "func":
                        row.update(
                            {
                                "native_" + k: j
                                for k, j in safe_skill(x, forecast(c, x, t, b, N0)).items()
                            }
                        )
                row.update(verdict(row))
                records.append(row)
    dump(WORK / (c + "_comparisons" + ("_early" if first else "") + ".json"), records)
    print(c, "holdout checked", len(records), flush=True)
    return records
