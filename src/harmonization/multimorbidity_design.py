"""Multimorbidity phenotypes, first-visit norms and prespecified, local-only sensitivity sets."""

from src.config import manifest
import numpy as np
import pandas as pd
from src.harmonization.vital_mortality import MAIN, ROOT, _key, _get, _one
from src.harmonization.exposures import classify, _groups, SPECS
from src.harmonization.panel_builder import Intervals, read, N, rate
from src.harmonization.mortality import death_end


def _baseline(x, v, at):
    selected = at & ~v.pid.where(at).duplicated().to_numpy()
    return v.pid.map(
        pd.Series(np.asarray(x)[selected], index=v.pid.to_numpy()[selected])
    ).to_numpy()


def _norm(scores, age, edu, v, at, floor=True):
    # One 50–64 observation per person; choose the first with observed score.
    scores = np.asarray(scores, float)
    main = np.full(len(age), np.nan)
    q10 = main.copy()
    info = {}
    for k in (1, 2, 3):
        ok = (edu == k) & np.isfinite(scores)
        sel = ok & at & (age >= 50) & (age < 65)
        first = sel & ~v.pid.where(sel).duplicated().to_numpy()
        x = scores[first]
        if len(x) < 10:
            raise ValueError("insufficient reference sample")
        m, s, q = float(x.mean()), float(x.std(ddof=1)), float(np.quantile(x, 0.1))
        tau = m - 1.5 * s
        info["edu" + str(k)] = dict(n_ref=N(len(x)), mean=m, sd=s, threshold=tau, p10=q)
        main[ok] = scores[ok] < tau
        q10[ok] = scores[ok] <= q
    if floor:
        atfloor = np.isfinite(scores) & (scores <= 1)
        main[atfloor] = 1
        q10[atfloor] = 1
    return main, q10, info


def _views(group):
    return dict(
        G0=(group >= 0) & (group < 3),
        G1=group == 3,
        G2=group >= 4,
        G3=group == 7,
        PP_only=group == 4,
        PC_only=group == 5,
        unknown=group < 0,
    )


def _counts(group, age, at, pid):
    cut = {
        "50-69": (age >= 50) & (age < 70),
        "70-85": (age >= 70) & (age <= 85),
        "85+": age > 85,
        "all": age >= 50,
    }
    return {
        band: {
            name: N((at & sel & g).sum()) if np.unique(pid[at & sel & g]).size >= 10 else "<10"
            for name, g in _views(group).items()
        }
        for band, sel in cut.items()
    }


def _concord(a, b, at):
    ok = at & (a >= 0) & (b >= 0)
    x, y = a[ok], b[ok]
    if len(x) < 10:
        return {"n": "<10"}
    agree = float(np.mean(x == y))
    pe = float(
        np.bincount(x, minlength=8).astype(float) @ np.bincount(y, minlength=8) / len(x) ** 2
    )
    return dict(
        n=N(len(x)), agreement=agree, kappa=float((agree - pe) / (1 - pe)) if pe < 1 else None
    )


def _aux(c, v):
    cols = {
        "charls": [
            "hrural",
            "marry",
            "total_cognition",
            "z_cog29",
            "income_total",
            "hatotfa",
            "hctot",
            "hhcperc",
        ],
        "elsa": ["mstath"],
    }.get(c, ["rural", "mstath"])
    key = MAIN[c][1]
    x = _get(ROOT / "core" / f"{c}.parquet", [key, "wave", *cols])
    x.index = pd.MultiIndex.from_arrays([_key(x[key.lower()], c), x.wave])
    idx = pd.MultiIndex.from_arrays([_key(v.person, c), v.wave])
    assert x.index.is_unique and idx.isin(x.index).all()
    return x[cols].reindex(idx).astype(float).reset_index(drop=True)


def _economy(v, aux, at, info):
    pa = manifest()["F08915"]
    fields = {
        "cperc": ["hh" + str(w) + "cperc" for w in range(1, 5)],
        "ctot": ["hh" + str(w) + "ctot" for w in range(1, 5)],
    }
    for a in ("atotfa", "atotf", "atotb"):
        fields[a] = [("hh" if w <= 2 and a != "atotfa" else "h") + str(w) + a for w in range(1, 5)]
    raw = _get(pa, ["ID"] + sum(fields.values(), []))
    wide = _one(raw, "ID", "charls", _key(v.person, "charls"))
    sources = {k: aux[k].to_numpy() for k in ["income_total", "hatotfa", "hctot", "hhcperc"]}
    for name, seq in fields.items():
        vals = np.full(len(v), np.nan)
        for j, field in enumerate(seq, 1):
            sel = v.wave.eq(j).to_numpy()
            vals[sel] = wide[field].to_numpy(float)[sel]
        sources[name] = vals
    first = at & ~v.pid.where(at).duplicated().to_numpy()
    summary = {}
    for k, values in sources.items():
        measured = np.isfinite(values)
        summary[k] = dict(
            all_core=float(measured.mean()),
            starts=float(measured[at].mean()),
            first_start=float(measured[first].mean()),
            by_wave={str(i): float(measured[v.wave == i].mean()) for i in range(1, 6)},
        )
    choice = next(
        (
            k
            for k in ("cperc", "ctot", "atotb", "atotf", "atotfa", "hatotfa")
            if summary[k]["first_start"] >= 0.8
        ),
        "cperc",
    )
    vals = sources[choice]
    q = np.nanquantile(vals[first], [1 / 3, 2 / 3])
    terc = np.where(
        np.isfinite(vals), 1.0 + (vals > q[0]).astype(float) + (vals > q[1]).astype(float), np.nan
    )
    info["economic_audit"] = dict(
        coverage=summary,
        sensitivity=choice,
        eligible_80=summary[choice]["first_start"] >= 0.8,
        cutpoints=q.tolist(),
        definition="Choose per capita consumption first if coverage at the first eligible visit reaches 80%, followed by alternative spending and asset measures.",
    )
    return _baseline(terc, v, at)


def build(c, extra=False, payload=None, reference=None):
    if payload is None:
        v, items = read(c)
        Y = v[items].to_numpy(float)
        death = death_end(c, v, int(v.wave.max()))
        o = Intervals(c, v, Y, death)
    else:
        v, items, Y, death, o = payload
    d = o.frame()

    at = v.index.isin(d.index if reference is None else reference)
    x, dis, six, psy, psy4, mem, repairs, q = classify(c, v, at, provide=True)
    x.loc[o.f <= 0, "care"] = np.nan
    age = v.age.to_numpy(float)
    edu = x.edu.to_numpy(float)
    pid = v.pid.to_numpy()
    cog, p10, ref = _norm(mem, age, edu, v, at)
    info = dict(
        norms={"recall": ref},
        norm_rule="Use first eligible scores at ages 50-64 by education. Threshold: below mean minus 1.5 SD or at most one. Sensitivity: tenth percentile or multidimensional score.",
        age_rule="Ages 50-69, 70-85 inclusive, and over 85.",
        repairs=repairs,
        economy=SPECS[c][-1],
        wealth_cutpoints=q,
        age_groups={},
        agreement={},
    )
    x["group_old"] = x.group
    x["group"] = _groups(dis, psy, cog)
    x["psy"] = psy
    x["cog_positive"] = cog
    for k, name in enumerate(
        ["hibpe", "diabe", "cancre", "lunge"]
        + ([] if c == "mhas" else ["hearte"])
        + ["stroke", "arthre"]
    ):
        x[name] = dis[:, k]
    x["next_group"] = np.r_[x["group"].to_numpy()[1:], -1]
    x["end_f"] = np.r_[np.where(o.n[1:] > 0, o.f[1:], np.nan), np.nan]
    x["end_coverage"] = np.r_[np.isfinite(Y[1:]).mean(axis=1), 0.0]
    x["group6"] = _groups(six, psy, cog)
    x["group4"] = _groups(dis, psy4, cog)
    x["group_c1a"] = _groups(dis, psy, p10)
    x["group_cog21"] = -1
    x["group_cog29"] = -1
    x["disease_n"] = np.where(np.isfinite(dis).all(axis=1), np.nansum(dis, axis=1), np.nan)
    # Retain the exact deficit count for balancing without rounding f * nominal item count.
    x["deficit_n"] = np.nansum(Y, axis=1).astype(int)
    x["wealth_alt"] = np.nan
    aux = _aux(c, v)
    m = aux.marry if c == "charls" else aux.mstath
    x["married"] = np.where(m.notna(), m.isin([1, 2, 3]).astype(float), np.nan)
    x["urban"] = (
        1.0 - aux.hrural if c == "charls" else (1.0 - aux.rural if "rural" in aux else np.nan)
    )
    versions = {"age_stratified": "group_old", "young_reference": "group", "C1a": "group_c1a"}
    if c == "charls":
        for src, k in [("total_cognition", "cog21"), ("z_cog29", "cog29")]:
            values = aux[src].to_numpy(float)
            a, _, r = _norm(values, age, edu, v, at, False)
            x["group_" + k] = _groups(dis, psy, a)
            info["norms"][k] = r
            info["norms"][k]["all_core_coverage"] = float(np.isfinite(values).mean())
            info["norms"][k]["start_coverage"] = float(np.isfinite(values[at]).mean())
            versions[k] = "group_" + k
        x["wealth_alt"] = _economy(v, aux, at, info)
    for name, col in versions.items():
        info["age_groups"][name] = _counts(x[col].to_numpy(), age, at, pid)
        if name != "young_reference":
            info["agreement"][name] = _concord(x.group.to_numpy(), x[col].to_numpy(), at)
    first = o.valid & (age >= 50) & (v.entry.le(89).to_numpy() if c == "elsa" else True)
    fixed = _baseline(x.group, v, first)
    x["group_fixed"] = np.where(np.isfinite(fixed), fixed, -1).astype(int)
    info["fixed_rule"] = (
        "Hold group fixed at first interview with age at least 50 and at least 80% functional completeness, including unknown status."
    )
    d = d.join(x.drop(columns=["group15", "group10", "group_complete"]))
    d.loc[d.dead, "next_group"] = -1
    d.loc[d.dead, "end_f"] = np.nan
    if extra:
        _weight(c, v, Y, o, d, x, info)
    return d, info


def _matrix(age, func, sex, edu, group, waves=None):
    # Keep explicit missing categories. Every group is a mutually exclusive
    # component, including isolated psychological/cognitive presentations.
    arrays = [np.ones(len(age)), (age - 70.0) / 10.0, func]
    for cat in [sex, edu, group, waves]:
        if cat is None:
            continue
        z = np.nan_to_num(np.asarray(cat, float), nan=-1)
        levels, n = np.unique(z, return_counts=True)
        arrays.extend((z == k).astype(float) for k in levels if k != levels[np.argmax(n)])
    return np.column_stack(arrays)


def _fitlogit(X, y):
    from scipy.special import expit

    # Ridge only for numerical regularization of rare nuisance levels.
    y = np.asarray(y, float)
    b = np.zeros(X.shape[1])
    b[0] = np.log(y.mean() / (1 - y.mean()))
    penalty = np.full(len(b), 1e-6)
    penalty[0] = 0.0
    for i in range(100):
        eta = X @ b
        p = expit(eta)
        U = X.T @ (y - p) - penalty * b
        if np.max(np.abs(U)) / len(y) < 1e-10:
            break
        H = (X.T * (p * (1 - p))) @ X + np.diag(penalty)
        step = np.linalg.solve(H, U)
        base = float(np.logaddexp(0.0, eta).sum() - eta @ y + np.dot(b * penalty, b) / 2)
        for j in range(25):
            trial = b + step
            u = X @ trial
            ll = float(np.logaddexp(0.0, u).sum() - u @ y + np.dot(trial * penalty, trial) / 2)
            if ll <= base + 1e-9:
                break
            step *= 0.5
        else:
            raise RuntimeError("logistic line search")
        b = trial
    else:
        raise RuntimeError("logistic failure")
    g = float(np.max(np.abs(U)) / len(y))
    return np.clip(expit(X @ b), 1e-8, 1 - 1e-8), g


def _balance(X, treated, w):
    treated = np.asarray(treated) == 1
    m1 = np.average(X[treated], axis=0, weights=w[treated])
    m0 = np.average(X[~treated], axis=0, weights=w[~treated])
    s = np.sqrt(0.5 * (X[treated].var(axis=0) + X[~treated].var(axis=0)))
    return float(np.max(np.abs(m1 - m0) / np.where(s > 1e-10, s, np.inf)))


def _ess(w):
    return float(w.sum() ** 2 / np.dot(w, w)) if len(w) >= 10 and w.sum() > 0 else None


def _weight(c, v, Y, o, d, x, info):
    # Rebound uses records corresponding to the same respondent and item
    # in two adjacent valid survey intervals. Missing third values do not count.
    i = d.loc[~d.dead].index.to_numpy()
    i = i[o.adj[i + 1]]
    rebound = np.zeros(len(v), dtype=int)
    rebound[i] = np.sum((Y[i] == 1) & (Y[i + 1] == 0) & (Y[i + 2] == 1), axis=1)
    d["rebound"] = rebound[d.index]
    assert (d.rebound <= d.n10).all()
    info["rebound_intervals"] = N((d.rebound > 0).sum())
    info["rebound_items"] = N(d.rebound.sum())
    # Include potential starts with no next visit. Death is an observed
    # terminal event and is not up-weighted as a completed visit.
    waves = v.wave.to_numpy()
    schedule = np.isin(waves, np.unique(waves) - 1)
    if c == "mhas":
        schedule &= waves != 2
    keep = v.age.ge(50).to_numpy() & o.valid & schedule & v.date.notna().to_numpy()
    if c == "elsa":
        keep &= v.entry.le(89).to_numpy()
    assert keep[d.index].all()
    observed = v.index.isin(d.loc[~d.dead].index)[keep].astype(float)
    w = waves[keep]
    A = _matrix(v.age.to_numpy()[keep], o.f[keep], x.sex[keep], x.edu[keep], x.group[keep], w)
    den, err = _fitlogit(A, observed)
    num = np.bincount(w, weights=observed) / np.maximum(1, np.bincount(w))
    increment = np.zeros(len(v))
    increment[keep] = np.where(observed == 1, np.log(np.maximum(num[w], 1e-8) / den), 0.0)
    # Reset product after each nonconsecutive observation gap.
    p = d.pid.to_numpy()
    ix = d.index.to_numpy()
    reset = np.r_[True, (p[1:] != p[:-1]) | (np.diff(ix) != 1) | (np.diff(d.w.to_numpy()) != 1)]
    log_weights = np.cumsum(increment[ix])
    starts = np.maximum.accumulate(np.where(reset, np.arange(len(d)), 0))
    prior = np.r_[0.0, log_weights[:-1]][starts]
    untrimmed = np.exp(log_weights - prior)
    clip = np.quantile(untrimmed, [0.01, 0.99])
    d["ipc"] = np.clip(untrimmed, *clip)
    assert np.isfinite(d.ipc).all() and (d.ipc > 0).all()
    info["ipcw"] = dict(
        potential_starts=N(keep.sum()),
        observed=N(observed.sum()),
        completed_rate=rate(observed.sum(), len(observed)),
        denominator_quantiles=np.quantile(den, [0.01, 0.5, 0.99]).tolist(),
        truncation=clip.tolist(),
        mean=float(d.ipc.mean()),
        ess=_ess(d.ipc.to_numpy()),
        gradient=err,
        method="Wave-stabilized observation weights conditional on age, sex, education, function, phenotype and wave. Accumulate within observed sequences, inherit at death and truncate at the first and 99th percentiles.",
    )
    # Pre-exposure variables measured at each interval origin. Do not turn
    # structurally skipped care questions into care=0.
    risk = d.f.gt(0) & d.care.isin([0, 1])
    z = d.loc[risk]
    treat = z.care.to_numpy(float)
    X = _matrix(z.age.to_numpy(), z.deficit_n.to_numpy() / 4, z.sex, z.edu, z.group)
    ps, g = _fitlogit(X, treat)
    w = np.where(treat == 1, 1 - ps, ps)
    d["ow"] = 0.0
    d.loc[risk, "ow"] = w
    info["care_ow"] = dict(
        intervals=N(len(z)),
        yes=N(treat.sum()),
        no=N(len(z) - treat.sum()),
        ess_yes=_ess(w[treat == 1]),
        ess_no=_ess(w[treat == 0]),
        gradient=g,
        max_smd_before=_balance(X, treat, np.ones(len(z))),
        max_smd_after=_balance(X, treat, w),
        ps_quantiles=np.quantile(ps, [0.01, 0.5, 0.99]).tolist(),
        method="Overlap weights conditional on deficit count, age, sex, education and phenotype among adults with difficulties and known help status.",
    )
