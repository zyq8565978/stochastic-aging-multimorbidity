"""The cohort module supplies the household split, with no tuning on held-out outcomes.

Only aggregate dictionaries or aggregate tables leave this module. 'schedule' and
'survival_pairs' are transient internal helpers shared by the panel CTMC.
"""

from src.config import BOOTSTRAP_REPS
import numpy as np
import pandas as pd
from src.harmonization.runtime_utils import N, OUT, WORK, load, rate, seed, serial
import scipy.special as sp
from scipy.sparse import csr_matrix
from src.stochastic_dynamics.ode_model import exr

YEARS = (2, 4, 6)
AGES = ["50-59", "60-69", "70-79", "80-84", "85+"]
F0 = [0, 0.05, 0.15, 0.25, 0.40, 0.65]
MAIN = ["S0_clean", "G1", "PP_2+", "PC_2+", "G3_2+"]
ALL = MAIN + ["S0_iso", "PP_1", "PC_1", "P1_both", "P0_both", "Unknown"]
ENGINES = ["ode", "integral", "ctmc"]
# Frozen prior to looking at this split's data. Planned post-audit, not pre-study.
LIMITS = dict(mean=0.035, tail=0.075, survival=0.060)


def agebin(a):
    return np.searchsorted([60.0, 70.0, 80.0, 85.0], np.asarray(a), side="right")


def schedule(c, v, h):
    """Predetermine landmark wave by the training households' survey calendar.
    ELSA stops mortality updating at wave 6. Do not cross SHARE 2-4 or MHAS 2-3."""
    cal = v.loc[~v.test].groupby("wave").date.median().to_dict()
    plan = {}
    for w, t in cal.items():
        vals = []
        for q, r in cal.items():
            if q <= w or (c == "elsa" and q > 6):
                continue
            if c in ["mhas", "share"] and w <= 2 < q:
                continue
            dt = round((r - t) * 24) / 24
            if dt >= h - 1 and (dt < h + 1 or h == 6 and dt == 7):
                vals.append((abs(dt - h), int(q), dt))
        if vals:
            _, u, dt = min(vals)
            plan[int(w)] = (u, float(dt))
    return plan


def survival_pairs(c, d, v, death, h):
    """Planned wave endpoints, including earlier deaths. Never use time-to-death
    as the prediction time. Unconfirmed status without endpoint visit is censored."""
    plan = schedule(c, v, h)
    s = d.loc[d.test & d.w.isin(plan)].copy()
    q = s.w.map({w: p[0] for w, p in plan.items()}).to_numpy(int)
    T = s.w.map({w: p[1] for w, p in plan.items()}).to_numpy(float)
    rows = pd.MultiIndex.from_arrays([v.pid, v.wave]).get_indexer(
        pd.MultiIndex.from_arrays([s.pid, q])
    )
    dd = np.isfinite(death[0])
    conf = pd.Series(v.wave.to_numpy()[dd] + 1, index=v.pid.to_numpy()[dd])
    assert conf.index.is_unique
    dw = s.pid.map(conf).to_numpy(float)
    died = (s.w.to_numpy() < dw) & (dw <= q)
    assert not np.any((rows >= 0) & died)
    t = pd.DataFrame(dict(target=rows, dead=died, plan=T, wave_to=q), index=s.index)
    return t.loc[died | (rows >= 0)].copy()


def support(d):
    # Unique people within each age-by-group cell, not summed over subcells.
    a = agebin(d.age)
    b = np.searchsorted(F0[1:], d.f.to_numpy(), side="right")
    t = d[["pid", "cluster", "n01", "n10", "n00", "n11", "dead", "state"]]
    grid = []
    wide = []
    envelope = {}

    def counts(s):
        n = s.pid.nunique()

        def safe(j):
            return N(j) if (n >= 10 and s.cluster.nunique() >= 10) or j < 10 else None

        def change(k):
            sub = s.loc[s[k] > 0]
            return (
                safe(s[k].sum())
                if (sub.pid.nunique() >= 10 and sub.cluster.nunique() >= 10) or s[k].sum() < 10
                else None
            )

        u = s.loc[~s.dead]
        R0 = (u.n01 + u.n00).sum()
        R1 = (u.n10 + u.n11).sum()
        dense = (
            u.pid.nunique() >= 100
            and u.n01.sum() >= 50
            and u.n10.sum() >= 50
            and (u.n01 > 0).sum() >= 10
            and (u.n10 > 0).sum() >= 10
        )
        return dict(
            people=safe(n),
            households=safe(s.cluster.nunique()),
            intervals=safe(len(s)),
            visit_people=safe(u.pid.nunique()),
            visits=safe(len(u)),
            deaths=change("dead"),
            risk0=safe(R0),
            risk1=safe(R1),
            n01=change("n01"),
            n10=change("n10"),
            dense=bool(dense),
        )

    for j, lbl in enumerate(AGES):
        for k in [-1, *range(len(F0))]:
            u = t.loc[(a == j) & ((b == k) if k >= 0 else True)]
            missing = u.state.eq("Unknown")
            frac = rate(missing.sum(), len(u)) if u.loc[missing, "pid"].nunique() >= 10 else None
            subset = {g: x for g, x in u.groupby("state")}
            for g in ["overall", *ALL]:
                sub = u if g == "overall" else subset.get(g, u.iloc[0:0])
                x = dict(
                    age=lbl,
                    group=g,
                    f_lo=F0[k] if k >= 0 else None,
                    f_hi=(F0 + [1.0])[k + 1] if k >= 0 else None,
                    unknown_in_age_f=frac,
                    **counts(sub),
                )
                (grid if k >= 0 else wide).append(x)
    for g in ["overall", *ALL]:
        dense = [r["age"] for r in wide if r["group"] == g and r["dense"]]
        envelope[g] = dict(bands=dense, last=dense[-1] if dense else None)
    return dict(
        cells=grid,
        age_group=wide,
        dense_limit=envelope,
        rule="Support requires 100 distinct respondents, at least 50 changes each way and at least 10 intervals with each type of change. The final age band is open.",
    )


def matched(c, d, v, Y, h):
    # Choose a single real visit per origin and horizon, blinded to deficit level.
    # Include nonadjacent visits. At least 80% of items are observed at BOTH ends.
    rows = d.index.to_numpy()
    w = v.wave.to_numpy()
    ix = v.pid.to_numpy()
    tm = v.date.to_numpy()
    m = Y.shape[1]
    minobs = int(np.ceil(0.8 * m))
    best = np.full(len(d), np.inf)
    target = np.full(len(d), -1, int)
    for offset in range(1, int(w.max() - w.min()) + 1):
        nxt = np.minimum(rows + offset, len(v) - 1)
        ok = (ix[rows] == ix[nxt]) & (w[nxt] > w[rows])
        if c in ("mhas", "share"):
            ok &= ~((w[rows] <= 2) & (w[nxt] > 2))
        dt = np.round((tm[nxt] - tm[rows]) * 12) / 12
        ok &= (
            (dt >= h - 1) & ((dt < h + 1) | ((h == 6) & (dt == 7))) & (abs(dt - h) < best - 1.0e-8)
        )
        idx = np.flatnonzero(ok)
        if not len(idx):
            continue
        keep = (np.isfinite(Y[rows[idx]]) & np.isfinite(Y[nxt[idx]])).sum(1) >= minobs
        idx = idx[keep]
        best[idx] = abs(dt[idx] - h)
        target[idx] = nxt[idx]
    z = target >= 0
    s = d.loc[z, ["pid", "cluster", "age", "f", "edu", "group_train", "state_train", "test"]].copy()
    i = rows[z]
    j = target[z]
    assert (ix[i] == ix[j]).all() and (s.test.to_numpy() == v.test.to_numpy()[j]).all()
    L = Y[i]
    R = Y[j]
    s["dt"] = np.round((tm[j] - tm[i]) * 12) / 12
    for x, y in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        s[f"n{x}{y}"] = ((L == x) & (R == y)).sum(1)
    s["n0"] = s.n00 + s.n01
    s["n1"] = s.n10 + s.n11
    s["m"] = s.n0 + s.n1
    s["end"] = (s.n01 + s.n11) / s.m
    s["agebin"] = agebin(s.age)
    return s


def prob(b, mode, f, age, dt, steps=8):
    # Baseline f stays fixed. The two directional hazards evolve with age.
    b = np.asarray(b).reshape(3, 3)
    f = np.asarray(f, float)
    age = np.asarray(age, float)
    dt = np.asarray(dt, float)
    d, r, h = [np.exp(x + y * f + t * age) for x, y, t in b]
    surv = np.exp(-h * dt * np.exp(exr(dt * b[2, 2])[0]))
    if mode == "integral":
        p, q = [-np.expm1(-x * dt * np.exp(exr(dt * t)[0])) for x, t in zip([d, r], b[:2, 2])]
    elif mode == "ctmc":
        a = -np.expm1(-dt * (d + r)) / (d + r)
        p = d * a
        q = r * a
    elif mode == "ode":
        p = q = 0.0
        t = dt / steps
        for k in range(steps):
            D = d * np.exp(b[0, 2] * t * (k + 0.5))
            R = r * np.exp(b[1, 2] * t * (k + 0.5))
            u = D + R
            v = -np.expm1(-u * t)
            p = p * (1 - v) + v * D / u
            q = q * (1 - v) + v * R / u
    else:
        raise KeyError("engine")
    return p, q, surv


def score(s, p, x):
    # Proper score per matched at-risk item, not per row of aggregated counts.
    n = s["n" + x].to_numpy()
    k = s["n" + x + ("1" if x == "0" else "0")].to_numpy()
    den = n.sum()
    keep = n > 0
    persons = s.loc[keep, "pid"].nunique()
    hh = s.loc[keep, "cluster"].nunique()
    if min(persons, hh) < 10:
        return {}
    p = np.clip(p, 1.0e-14, 1 - 1.0e-14)
    brier = (k @ (1 - p) ** 2 + (n - k) @ p**2) / den
    reveal = s.loc[k > 0, "pid"].nunique() >= 10 and s.loc[n > k, "pid"].nunique() >= 10
    if not reveal:
        return dict(people=N(persons), at_risk=N(den), events="<10" if k.sum() < 10 else None)
    return dict(
        people=N(persons),
        at_risk=N(den),
        events=N(k.sum()),
        observed=k.sum() / den,
        predicted=n @ p / den,
        log_loss=-(k @ np.log(p) + (n - k) @ np.log1p(-p)) / den,
        brier=brier,
        rmse=np.sqrt(brier),
        rate_rmse=np.sqrt(np.average((k[keep] / n[keep] - p[keep]) ** 2, weights=n[keep])),
    )


def dispersion(s, b):
    # Moment estimates from training households only, by direction and horizon.
    p, q, _ = prob(b, "ode", s.f, s.age, s.dt)
    pars = []
    detail = {}
    for tag, n, k, u in [
        ("damage", s.n0.to_numpy(), s.n01.to_numpy(), p),
        ("repair", s.n1.to_numpy(), s.n10.to_numpy(), q),
    ]:
        ok = n >= 2
        n = n[ok]
        k = k[ok]
        u = u[ok]
        # Unbiased pairwise residual product when mean model is correct.
        den = (n * (n - 1) * u * (1 - u)).sum()
        num = (k * (k - 1) - 2 * u * k * (n - 1) + u * u * n * (n - 1)).sum()
        rho0 = num / den if den > 0 else 0.0
        rho = float(np.clip(rho0, 0.0, 0.99))
        pars.append(rho)
        detail[tag] = dict(train_intervals=N(len(n)), rho_raw=rho0, rho=rho)
    return tuple(pars), detail


def endpoint_pmf(n, u, rho):
    # Return probabilities at x=0,1,2 only. With m=12..15, f<.2 amounts to count <=2.
    u = np.clip(u, 1.0e-12, 1 - 1.0e-12)
    if rho == 0:
        z = np.exp(n * np.log1p(-u))
        a = z * n * u / (1 - u)
        b = a * (n - 1) * u / (2 * (1 - u))
        return z, a, b
    s = 1 / rho - 1
    alpha = s * u
    beta = s * (1 - u)
    z = np.exp(sp.betaln(alpha, beta + n) - sp.betaln(alpha, beta))
    a = z * n * alpha / np.maximum(beta + n - 1, 1.0e-12)
    b = a * np.maximum(n - 1, 0.0) * (alpha + 1) / (2 * np.maximum(beta + n - 2, 1.0e-12))
    return z, a, b


def forecast(s, p, q, rho=(0.0, 0.0)):
    n = s.n0.to_numpy()
    k = s.n1.to_numpy()
    m = n + k
    assert np.all((m >= 12) & (m <= 15))
    a, b, c = endpoint_pmf(n, p, rho[0])
    u, v, w = endpoint_pmf(k, 1 - q, rho[1])
    tail = 1 - (a * (u + v + w) + b * (u + v) + c * u)
    assert np.all((tail >= -1.0e-7) & (tail <= 1 + 1.0e-7))
    mu = (n * p + k * (1 - q)) / m
    var = (
        n * p * (1 - p) * (1 + (n - 1) * rho[0]) + k * q * (1 - q) * (1 + (k - 1) * rho[1])
    ) / m**2
    return dict(mean=mu, variance=var, zero=a * u, tail=np.clip(tail, 0, 1), p01=p, p10=q)


def calibration_cells(h, s, spairs, models, pred):
    # Cell = horizon x baseline age. Equal visit-pair weights within cell.
    # Across cells weight by distinct participants (not the number of items).
    cells = []
    bench = []
    modes = list(pred)
    for a, label in enumerate(AGES):
        i = s.agebin.eq(a).to_numpy()
        r = s.loc[i]
        idx = spairs.agebin.eq(a).to_numpy()
        y = r.end.to_numpy()
        n = r.pid.nunique()
        k = r.cluster.nunique()
        t = spairs.loc[idx]
        ns = t.pid.nunique()
        ks = t.cluster.nunique()
        cases = y >= 0.2
        zeros = y == 0
        usable = min(n, k) >= 10

        def enough(x):
            return r.loc[x, "pid"].nunique() >= 10 and r.loc[~x, "pid"].nunique() >= 10

        et = usable and enough(cases)
        ez = usable and enough(zeros)
        ev = usable and r.loc[~zeros, "pid"].nunique() >= 10
        es = (
            min(ns, ks) >= 10
            and t.loc[t.dead, "pid"].nunique() >= 10
            and t.loc[~t.dead, "pid"].nunique() >= 10
        )
        for key in modes:
            rec = dict(
                horizon=h,
                age=label,
                engine=key,
                people=N(n),
                visits=N(len(r)) if usable else "<10",
                survival_people=N(ns),
                survival_intervals=N(len(t)) if min(ns, ks) >= 10 else "<10",
                metrics={},
            )
            z = rec["metrics"]
            pr = pred[key]

            def pair(o, p):
                return dict(observed=float(o), predicted=float(p))

            if ev:
                mu = pr["mean"][i]
                var = pr["variance"][i]
                z["mean"] = pair(y.mean(), mu.mean())
                z["variance"] = pair(y.var(), var.mean() + mu.var())
            if et:
                z["tail"] = pair(cases.mean(), pr["tail"][i].mean())
            if ez:
                z["zero"] = pair(zeros.mean(), pr["zero"][i].mean())
            if usable:
                for tag in ["0", "1"]:
                    field = "p01" if tag == "0" else "p10"
                    sc = score(r, pr[field][i], tag)
                    if "observed" in sc:
                        z[field] = pair(sc["observed"], sc["predicted"])
            if es:
                z["survival"] = pair(1 - t.dead.mean(), pr["survival"][idx].mean())
            cells.append(rec)
        if ev:
            a0 = pred["ode"]
            a1 = pred["ode_neff"]
            mu = a0["mean"][i]
            # Within-age contributions for paired conditional bootstrap, with
            # separate weights for distinct persons and repeated observations.
            bench.append(
                (
                    h,
                    et,
                    r.cluster.to_numpy(int),
                    np.column_stack(
                        (
                            ~r.pid.duplicated(),
                            np.ones(len(r)),
                            cases,
                            a0["tail"][i],
                            a1["tail"][i],
                            y,
                            y * y,
                            mu,
                            mu * mu + a0["variance"][i],
                            mu * mu + a1["variance"][i],
                        )
                    ),
                )
            )
    return cells, bench


def calibration(cells):
    z = {}
    for eng in ["ode", "ode_neff", "integral", "ctmc"]:
        z[eng] = {}
        for h in ["all", *YEARS]:
            m = z[eng][str(h)] = {}
            for tag in ["mean", "variance", "zero", "tail", "p01", "p10", "survival"]:
                pairs = []
                for r in cells:
                    if (
                        r["engine"] != eng
                        or (h != "all" and r["horizon"] != h)
                        or tag not in r["metrics"]
                    ):
                        continue
                    s = r["metrics"][tag]
                    w = r["survival_people" if tag == "survival" else "people"]
                    pairs.append((w, s["observed"], s["predicted"]))
                if not pairs:
                    m[tag] = dict(cells=0, observed=None, predicted=None, rmse=None, r2=None)
                    continue
                w, o, p = np.array(pairs).T
                w = w / w.sum()
                mse = w @ np.square(o - p)
                ss = w @ np.square(o - w @ o)
                m[tag] = dict(
                    cells=len(o),
                    observed=w @ o,
                    predicted=w @ p,
                    rmse=np.sqrt(mse),
                    bias=w @ (p - o),
                    r2=1 - mse / ss if len(o) >= 3 and ss > 1.0e-12 else None,
                )
    return z


def compare_neff(bench, sd, reps=BOOTSTRAP_REPS):
    """Conditional held-out family bootstrap. Never regenerate model fits from
    held-out households. Report paired differences in RMSE, corrected minus raw."""
    grp = np.unique(np.concatenate([row[2] for row in bench]))
    G = len(grp)
    rng = np.random.default_rng(sd)
    blocks = []
    for h, et, cl, x in bench:
        rows = np.searchsorted(grp, cl)
        sums = np.array([np.bincount(rows, weights=y, minlength=G) for y in x.T])
        blocks.append(sums)
    Z = csr_matrix(np.vstack(blocks))
    totals = np.empty((1 + reps, len(bench) * 10))
    totals[0] = Z @ np.ones(G)
    for j in range(1, reps + 1, 25):
        q = min(25, reps + 1 - j)
        weights = np.stack(
            [np.bincount(rng.integers(G, size=G), minlength=G) for _ in range(q)], axis=1
        )
        totals[j : j + q] = (Z @ weights).T
    nobs = totals.reshape(1 + reps, -1, 10)
    u = nobs[:, :, 0]
    vals = (nobs[:, :, 2:] / nobs[:, :, 1, None]).transpose(2, 0, 1)
    y, p, q, f, f2, m, m2, m3 = vals
    out = {}
    for h in ["all", *YEARS]:
        a = out[str(h)] = {}
        for tag, o, s0, s1 in [("tail", y, p, q), ("variance", f2 - f * f, m2 - m * m, m3 - m * m)]:
            sel = np.array([(h == "all" or r[0] == h) and (tag != "tail" or r[1]) for r in bench])
            if not np.any(sel):
                continue
            w = u[:, sel]

            def rmse(s):
                return np.sqrt((w * (s[:, sel] - o[:, sel]) ** 2).sum(1) / w.sum(1))

            diff = rmse(s1) - rmse(s0)
            r = diff[1:]
            r = r[np.isfinite(r)]
            assert len(r) >= 0.9 * reps
            a[tag] = dict(
                estimate=diff[0],
                ci95=np.percentile(r, [2.5, 97.5]),
                se=r.std(ddof=1),
                valid=N(len(r)),
                requested=reps,
                p_sign=min(1.0, 2 * (1 + min((r >= 0).sum(), (r <= 0).sum())) / (len(r) + 1)),
            )
    return out


def run(c):
    from src.harmonization.cohort_setup import setup, masks

    d, v, items, Y, death, o = setup(c)
    models = load(WORK / f"{c}_train.json")
    assert all(set(["overall", *MAIN, "G0", "G2"]).issubset(models[k]) for k in ENGINES)
    test = v.test.to_numpy()
    hh_train = v.loc[~test, "cluster"].unique()
    hh_test = v.loc[test, "cluster"].unique()
    assert not np.intersect1d(hh_train, hh_test).size
    # No use of test data to estimate risk models or overdispersion.
    out = dict(
        cohort=c,
        split=dict(
            train_households=N(len(hh_train)),
            test_households=N(len(hh_test)),
            seed=seed(c) + 4117,
            disjoint=True,
            test_fraction=len(hh_test) / (len(hh_train) + len(hh_test)),
        ),
        support=support(d),
        windows={},
        scores={},
        dispersion={},
        schedule={},
        calibration_cells=[],
    )
    bench = []
    enough = True
    for h in YEARS:
        key = str(h)
        m = matched(c, d, v, Y, h)
        s = m.loc[m.test]
        r = m.loc[~m.test]
        t = survival_pairs(c, d, v, death, h)
        t = t.join(d[["age", "pid", "f", "cluster"]])
        t["agebin"] = agebin(t.age)
        out["schedule"][key] = {
            w: dict(target_wave=q, interval=dt) for w, (q, dt) in schedule(c, v, h).items()
        }
        size = s.pid.nunique()
        homes = s.cluster.nunique()
        out["windows"][key] = dict(
            people=N(size),
            households=N(homes),
            visits=N(len(s)),
            median_dt=s.dt.median(),
            dt_iqr=np.percentile(s.dt, [25, 75]),
            survival_people=N(t.pid.nunique()),
            survival_intervals=N(len(t)),
            confirmed_deaths=N(t.dead.sum()),
            training_pairs=N(len(r)),
        )
        enough = bool(enough and size >= 200 and homes >= 100)
        rho, desc = dispersion(r, models["ode"]["overall"])
        scores = out["scores"][key] = {}
        pred = {}
        ms = masks(s, train=True)
        for group in ["overall", *MAIN, "G0", "G2"]:
            g = s.loc[ms[group]]
            group_scores = scores[group] = {}
            if min(g.pid.nunique(), g.cluster.nunique()) < 10:
                continue
            for eng in ENGINES:
                b = models[eng][group]
                p, q, _ = prob(b, eng, g.f, g.age, g.dt)
                group_scores[eng] = dict(p01=score(g, p, "0"), p10=score(g, q, "1"))
                if group == "overall":
                    surv = prob(b, eng, t.f, t.age, t.plan)[2]
                    pred[eng] = dict(**forecast(s, p, q), survival=surv)
                    if eng == "ode":
                        pred["ode_neff"] = dict(**forecast(s, p, q, rho), survival=surv)
        assert all(np.isfinite(x).all() for f in pred.values() for x in f.values())
        z = s.m.to_numpy() * pred["ode"]["variance"] / pred["ode_neff"]["variance"]
        desc.update(
            mean_effective_items=z.mean(),
            mean_nominal_items=s.m.mean(),
            median_effective_items=np.median(z),
        )
        out["dispersion"][key] = desc
        cells, contrib = calibration_cells(h, s, t, models, pred)
        out["calibration_cells"].extend(cells)
        bench.extend(contrib)
    cal = out["calibration"] = calibration(out["calibration_cells"])
    neff = out["neff_test"] = compare_neff(bench, seed(c) + 4421)
    for key, t in neff.items():
        for tag, row in t.items():
            assert (
                abs(
                    row["estimate"]
                    - (cal["ode_neff"][key][tag]["rmse"] - cal["ode"][key][tag]["rmse"])
                )
                < 1.0e-9
            )
    summary = cal["ode"]["all"]
    cells = min(summary[k]["cells"] for k in LIMITS)
    errors = {k: summary[k]["rmse"] for k in LIMITS}
    ok = {k: bool(errors[k] is not None and errors[k] <= cut) for k, cut in LIMITS.items()}
    approved = bool(enough and cells >= 9 and all(ok.values()))
    out["eligible"] = approved
    out["gate"] = dict(
        eligible=approved,
        thresholds=LIMITS,
        rmse=errors,
        pass_rmse=ok,
        minimum_cells=9,
        available_cells=cells,
        sufficient_n=enough,
        engine="ode",
    )
    out["methods"] = dict(
        gate="Require at least 200 repeat respondents and 100 households per window, at least nine evaluable cells per metric and RMSE below the specified limits. Absolute years require panel calibration.",
        targets="Use nearest valid visit in [1,3), [3,5), [5,7], preferring earlier ties. Use shared items with at least 80% coverage.",
        death="Survival uses observed interviews or confirmed deaths by the planned wave, including early deaths. ELSA mortality ends at wave six.",
        predictions="Start from the initial burden and propagate directly to the observed interval. Survival uses the planned interval. The ODE uses eight midpoint steps.",
        cal="Cells by age and duration, weighted across cells by people. Transitions within cells are weighted by at-risk items.",
        scores="Item-level log loss and Brier score. Rate RMSE weights transition errors by at-risk items.",
        neff="Estimate positive residual correlation by window and direction on training data. Compare beta-binomial and binomial convolution at a fixed mean.",
        uncertainty="Paired held-out household bootstrap conditional on training fits. Negative corrected-minus-original differences indicate improvement.",
    )
    return serial(out)


def tables(results):
    """Tabulate published numeric aggregates. Empty cells are never zero-imputed."""
    import csv

    freq = {}
    grids = []
    summary = []
    byage = []
    scores = []
    disp = []
    gate = []
    for c, res in results.items():
        source = c.upper()
        for key in ["age_group", "cells"]:
            for x in res["support"][key]:
                grids.append(dict(cohort=source, scope=key, **x))
        for eng, v in res["calibration"].items():
            for h, row in v.items():
                for k, x in row.items():
                    summary.append(dict(cohort=source, engine=eng, horizon=h, metric=k, **x))
        for row in res["calibration_cells"]:
            base = {k: v for k, v in row.items() if k != "metrics"}
            for metric in ("mean", "variance", "zero", "tail", "p01", "p10", "survival"):
                pair = row["metrics"].get(metric, {})
                byage.append(
                    dict(
                        cohort=source,
                        **base,
                        metric=metric,
                        observed=pair.get("observed"),
                        predicted=pair.get("predicted"),
                        reportable=metric in row["metrics"],
                    )
                )
        for h, groups in res["scores"].items():
            for group, mods in groups.items():
                for eng in ENGINES:
                    for k in ("p01", "p10"):
                        sc = mods.get(eng, {}).get(k, {})
                        scores.append(
                            dict(
                                cohort=source,
                                horizon=h,
                                group=group,
                                engine=eng,
                                metric=k,
                                **sc,
                                reportable="log_loss" in sc,
                            )
                        )
        for h, w in res["neff_test"].items():
            x = res["dispersion"].get(h, {})
            for metric, r in w.items():
                a = res["calibration"]["ode"][h][metric]
                b = res["calibration"]["ode_neff"][h][metric]
                disp.append(
                    dict(
                        cohort=source,
                        horizon=h,
                        metric=metric,
                        rmse_ode=a["rmse"],
                        rmse_neff=b["rmse"],
                        delta_rmse=r["estimate"],
                        lower95=r["ci95"][0],
                        upper95=r["ci95"][1],
                        bootstrap_se=r["se"],
                        valid=r["valid"],
                        p_sign=r["p_sign"],
                        r2_ode=a["r2"],
                        r2_neff=b["r2"],
                        rho_damage=x.get("damage", {}).get("rho"),
                        rho_repair=x.get("repair", {}).get("rho"),
                        effective_items=x.get("mean_effective_items"),
                        nominal_items=x.get("mean_nominal_items"),
                    )
                )
        for h, p in res["windows"].items():
            q = res["gate"]
            lo, hi = p["dt_iqr"]
            gate.append(
                dict(
                    cohort=source,
                    horizon=h,
                    **{k: v for k, v in p.items() if k != "dt_iqr"},
                    dt_q25=lo,
                    dt_q75=hi,
                    **{"all_windows_rmse_" + k: v for k, v in q["rmse"].items()},
                    **{"threshold_" + k: v for k, v in q["thresholds"].items()},
                    calibration_eligible=q["eligible"],
                    evaluable_cells_min=q["available_cells"],
                    **{k: v for k, v in res["split"].items() if k != "seed"},
                )
            )

    def save(name, rows):
        fn = "validation_" + name + ".csv"
        dest = OUT / "tables" / fn
        dest.parent.mkdir(exist_ok=True)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with dest.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        freq[fn] = len(rows)

    for name, data in [
        ("support", grids),
        ("holdout_calibration", summary),
        ("holdout_age_cells", byage),
        ("transition_scores", scores),
        ("effective_items", disp),
        ("eligibility", gate),
    ]:
        save(name, data)
    return freq
