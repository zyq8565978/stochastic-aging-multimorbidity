"""Hand dynamometry and separate KLoSA assistance validation.
All person-level arrays remain in memory. Parameter draws may be saved.
"""

from src.config import manifest
import numpy as np
import pandas as pd
from src.harmonization.runtime_utils import Intervals, N, describe, rate
from src.harmonization.vital_mortality import MAIN, ROOT, _get, _key, _one
from src.stochastic_dynamics.ode_model import (
    Likelihood,
    precondition,
    solve,
    values,
    weights,
    INITIAL,
)
from src.harmonization.multimorbidity_design import _norm
from src.harmonization.exposures import _groups

PAIRS = [
    ("G1", "G0"),
    ("G2", "G0"),
    ("G2", "G1"),
    ("G3", "G0"),
    ("G3", "G1"),
    ("G3", "G2"),
    ("PP", "G0"),
    ("PP", "G1"),
    ("PP", "PC"),
    ("PC", "G1"),
    ("PC", "G0"),
    ("edu1", "edu23"),
]
ASSIST = "dressb bathb eatb bedb_k toiltb medsb shopb moneyb mealsb phoneb".split()
DIS = "hibpe diabe cancre lunge hearte stroke arthre".split()


def masks(d, edu=False):
    g = d.group
    out = dict(G0=g.between(0, 2), G1=g.eq(3), G2=g.ge(4), G3=g.eq(7), PP=g.eq(4), PC=g.eq(5))
    if edu:
        out.update(edu1=d.edu.eq(1), edu23=d.edu.isin([2, 3]))
    return out


def proportion(mask):
    n = int(mask.sum())
    d = len(mask)
    return dict(n=N(n), denom=N(d), fraction=rate(n, d))


def korean_panel():
    fields = (
        "pid wave agey iwy iwm ragender raeducl cesd10a cesd10b cog_total radyear radmonth".split()
    )
    v = _get(ROOT / "core/klosa.parquet", fields + ASSIST + DIS)
    v = v.rename(
        columns=dict(
            pid="person", agey="age", iwy="year", iwm="month", ragender="sex", raeducl="edu"
        )
    )
    v = v.sort_values(["person", "wave"], ignore_index=True)
    for k in v.columns.drop("person"):
        v[k] = pd.to_numeric(v[k], errors="coerce").astype(float)
    v.wave = v.wave.astype(int)
    if v.person.isna().any() or v.duplicated(["person", "wave"]).any():
        raise ValueError()
    v["pid"] = pd.factorize(v.person)[0]
    v.age = v.age.where(v.age.between(1, 119))
    v.sex = v.sex.where(v.sex.isin([0, 1]))
    v.edu = v.edu.where(v.edu.isin([1, 2, 3]))
    v["date"] = (
        v.year.where(v.year.between(1990, 2025))
        + (v.month.where(v.month.between(1, 12)) - 0.5) / 12
    )
    v["entry"] = v.groupby("pid")["age"].transform("first")
    for k in ASSIST + DIS:
        v[k] = v[k].where(v[k].isin([0, 1]))
    for k in ["cesd10a", "cesd10b", "cog_total"]:
        v[k] = v[k].where(v[k].between(0, 30))
    waves = sorted(v.wave.unique().tolist())
    cat = manifest()
    aux = _get(cat["F12669"], ["pid", "hhid"] + [f"r{w}iwstat" for w in waves])
    x = _one(aux, "pid", "klosa", _key(v.person, "klosa")).reset_index(drop=True)
    fam = x.hhid.astype("string").str.strip().replace({"": pd.NA, ".": pd.NA})
    v["cluster"] = pd.factorize(fam.fillna("single_" + v.pid.astype("string")))[0]
    if v.groupby("pid").cluster.nunique().gt(1).any():
        raise ValueError()
    # Last live interview only. The core IWSTAT is not a tracking history.
    last = ~v.pid.duplicated(keep="last").to_numpy()
    dead = np.zeros(len(v), bool)
    limit = np.full(len(v), np.nan)
    for w in waves:
        if w + 1 not in waves:
            continue
        mask = last & v.wave.eq(w).to_numpy() & x[f"r{w + 1}iwstat"].isin([5, 6]).to_numpy()
        dead[mask] = True
        limit[mask] = v.loc[v.wave.eq(w + 1), "date"].median()
    event = (
        v.radyear.where(v.radyear.between(1990, 2025))
        + (v.radmonth.where(v.radmonth.between(1, 12)) - 0.5) / 12
    )
    dt = (event - v.date).to_numpy()
    exact = dead & np.isfinite(dt) & (dt >= -1e-7) & (dt <= 4.5)
    dd = np.where(
        exact,
        np.maximum(1 / 24, np.round(12 * dt) / 12),
        np.where(dead, limit - v.date.to_numpy(), np.nan),
    )
    Y = v[ASSIST].to_numpy(float)
    o = Intervals("klosa", v, Y, (dd, exact, {}))
    # Visits retain the six-month lower bound. Positive confirmed death
    # intervals up to 4.5 years are at risk from the moment of interview.
    ok = np.where(o.data.dead, o.data.dt.gt(0) & o.data.dt.le(4.5), o.data.dt.between(0.5, 4.5))
    o.eligible &= ok & o.data.complete_end.to_numpy()
    d = o.frame()
    # Full 10-item assistance panel. Avoid estimating FI from a changing item denominator.
    valid = np.isfinite(Y).all(1)
    d = d.loc[valid[d.index] & (d.dead.to_numpy() | np.roll(valid, -1)[d.index])].copy()
    at = v.index.isin(d.index)
    cog, _, ref = _norm(v.cog_total.to_numpy(), v.age.to_numpy(), v.edu.to_numpy(), v, at, False)
    cog[v.cog_total.le(9).to_numpy()] = 1
    mood = v.cesd10a.where(v.wave.isin([3, 4]), v.cesd10b)
    psy = np.where(mood.notna(), mood.ge(10).astype(float), np.nan)
    v["group"] = _groups(v[DIS].to_numpy(float), psy, cog)
    from src.harmonization.cohort_setup import assignment

    v["state"] = assignment(
        v[DIS].mask(v[DIS].eq(1).groupby(v.pid).cummax(), 1.0).to_numpy(float), psy, cog
    )
    v["f"] = o.f
    v["disease_n"] = v[DIS].sum(axis=1, min_count=len(DIS))
    d = d.join(v[["sex", "edu", "group", "disease_n", "state"]])
    all_early = dead & (dd > 0) & (dd < 0.5)
    eligible = all_early & v.age.ge(50).to_numpy() & valid
    assert np.array_equal(
        eligible, (d.dead & d.dt.lt(0.5)).reindex(v.index, fill_value=False).to_numpy()
    )

    audit = {
        "people": N(v.pid.nunique()),
        "visits": N(len(v)),
        "waves": {},
        "households": N(v.cluster.nunique()),
        "cluster": "F12669 household ID, with singleton clusters for missing identifiers.",
        "memory": "Within-education norm for initial eligible ages 50 to 64. A score below mean minus 1.5 SD or at most 9 denotes low cognition.",
        "ref": ref,
        "mood": "CES-D10a in waves 3 to 4 and CES-D10b in waves 5 to 8. Elevated at 10 of 30. No imputation or equivalence assumption.",
        "death": "Death at next interview status 5 or 6 without subsequent interview. Use month if valid, otherwise interval censoring at median next interview date. Same-month deaths receive 1/24 year.",
        "death_confirmed": N(dead.sum()),
        "confirmed_month": N(exact.sum()),
        "death_short_excluded": N((eligible & ~v.index.isin(d.index)).sum()),
        "early_source": N(all_early.sum()),
        "early_eligible": N(eligible.sum()),
        "early_same_month": N((eligible & (abs(dt) < 1.0e-7)).sum()),
        "early_kept": N((d.dead & d.dt.lt(0.5)).sum()),
        "early_pass": True,
        "diseases": DIS,
        "items": ASSIST,
        "item_missing": {s: N(v[s].isna().sum()) for s in ASSIST},
        "function_rule": "All ten items observed at consecutive baseline and living endpoints. Minimum baseline age is 50.",
        "function_panel": describe(d),
        "classified": describe(d[d.group.ge(0)]),
    }
    for w, t in v.groupby("wave"):
        audit["waves"][int(w)] = dict(
            year=int(t.year.median()),
            visits=N(len(t)),
            selected="cesd10a" if w < 5 else "cesd10b",
            **{k: proportion(t[k].notna()) for k in ["cesd10a", "cesd10b", "cog_total"]},
            classified_start=N((at[t.index] & t.group.ge(0).to_numpy()).sum()),
        )
    return v, d, audit


def grip_panel(c, v):
    cols = [f"{a}grip{i}" for a in "lr" for i in range(1, 4 if c == "elsa" else 3)]
    key = MAIN[c][1].lower() if c != "klosa" else "pid"
    z = _get(ROOT / "core" / f"{c}.parquet", [key, "wave", "lgrip", "rgrip", *cols]).sort_values(
        [key, "wave"], ignore_index=True
    )
    if not (np.array_equal(v.person, z[key]) and np.array_equal(v.wave, z.wave)):
        raise ValueError()
    trials = z[cols].to_numpy(float)
    single = z[["lgrip", "rgrip"]].to_numpy(float)
    raw = np.nanmax(single, axis=1)
    rederived = np.nanmax(trials, axis=1)
    mismatch = ~np.isclose(raw, rederived, equal_nan=True, atol=1e-4)
    invalid = np.isfinite(trials) & ((trials <= 0) | (trials > 100))
    # Prefer max(lgrip, rgrip). Where an out-of-range trial displaced a valid trial use filtered trials.
    g = np.where(
        np.isfinite(raw) & (raw > 0) & (raw <= 100),
        raw,
        np.nanmax(np.where(invalid, np.nan, trials), axis=1),
    )
    valid = np.isfinite(g)
    if not ((g[valid] > 0) & (g[valid] <= 100)).all():
        raise ValueError()
    x = v[
        [
            "pid",
            "cluster",
            "wave",
            "age",
            "date",
            "entry",
            "sex",
            "edu",
            "group",
            "disease_n",
            "f",
            "state",
        ]
    ].copy()
    x["kg"] = g
    at = valid & v.age.ge(50).to_numpy() & v.sex.notna().to_numpy()
    if c == "elsa":
        at &= v.entry.le(89).to_numpy()
    ref = x.loc[at & v.age.lt(65).to_numpy()].drop_duplicates("pid")
    if min(ref.sex.eq(a).sum() for a in [0, 1]) < 10:
        raise ValueError()
    p20 = [float(ref.loc[ref.sex.eq(a), "kg"].quantile(0.20)) for a in [0, 1]]
    rows = np.flatnonzero(valid & v.date.notna().to_numpy())
    i, j = rows[:-1], rows[1:]
    dt = np.round(12 * (x.date.to_numpy()[j] - x.date.to_numpy()[i])) / 12.0
    lo, hi = (2.5, 5.5) if c == "hrs" else (0.5, 4.5)
    p = x.pid.to_numpy()
    keep = (p[i] == p[j]) & at[i] & (dt >= lo) & (dt <= hi)
    d = x.iloc[i[keep]].copy()
    d["end_kg"] = g[j[keep]]
    d["dt"] = dt[keep]
    d["change"] = (d.end_kg - d.kg) / d.dt

    def desc(q):
        enough = q.pid.nunique() >= 10
        return dict(
            people=N(q.pid.nunique()),
            intervals=N(len(q)) if enough else "<10",
            median_dt=float(q.dt.median()) if enough else None,
            iqr_dt=q.dt.quantile([0.25, 0.75]).tolist() if enough else None,
        )

    audit = dict(
        columns=["lgrip", "rgrip"],
        trials=cols,
        unit="kg",
        range_rule="Maximum valid hand strength in (0,100] kg, using individual trials when summaries are missing.",
        trial_agreement=bool(not mismatch.any()),
        disagreements=N(mismatch.sum()),
        invalid_trial_visits=N(invalid.any(1).sum()),
        range_check_passed=True,
        raw_valid=proportion(np.isfinite(raw)),
        valid=proportion(valid),
        valid_people=N(x.loc[valid, "pid"].nunique()),
        valid_people_50=N(x.loc[at, "pid"].nunique()),
        median_kg={
            s: float(x.loc[at & x.sex.eq(a), "kg"].median())
            for a, s in enumerate(["female", "male"])
        },
        waves={int(w): proportion(t.kg.notna()) for w, t in x.groupby("wave")},
        gap=[lo, hi],
        pairs=desc(d),
        classified_pairs=desc(d[d.group.ge(0)]),
        p20_rule="Sex-specific 20th percentile at first valid measurement between ages 50 and 64. Use strict inequality.",
        p20={
            s: dict(cut=p20[a], n=N(ref.sex.eq(a).sum())) for a, s in enumerate(["female", "male"])
        },
    )
    return d, audit, p20, x, at


def check_gradient(obj, b):
    # Independent central differences at a perturbed parameter vector.
    t = b + np.linspace(-0.015, 0.015, len(b))
    h = 1e-5
    est = np.array([(obj(t + e)[0] - obj(t - e)[0]) / (2 * h) for e in np.eye(len(t)) * h])
    err = float(np.max(abs(est - obj(t)[1])))
    if not (err < 1e-7):
        raise ArithmeticError()
    return err


def quality(info, norms, err, B):
    info.update(
        status="ok",
        point_converged=True,
        requested=B,
        successful=N(len(norms) - 1),
        rate=(len(norms) - 1) / B,
        gradient_max=norms[0],
        bootstrap_gradient_max=max(norms[1:], default=None),
        gradient_error=err,
    )
    return info


class BinaryRate:
    """Pr(change by end)=1-exp[-dt exp(a+b*(age−70)/10+c*(male−.5))]."""

    def __init__(self, d):
        self.fam = d.cluster.to_numpy(int)
        self.event = d.transition.to_numpy(float)
        self.n = len(d)
        triples = np.rec.fromarrays([d.age.to_numpy(), d.sex.to_numpy(), d.dt.to_numpy()])
        _, ix, code = np.unique(triples, return_index=True, return_inverse=True)
        self.code = code.ravel()
        a = d.iloc[ix]
        self.X = np.column_stack((np.ones(len(a)), (a.age - 70) / 10, a.sex - 0.5))
        self.dt = a.dt.to_numpy()
        self.set_weights(None)

    def set_weights(self, w):
        q = w[self.fam] if w is not None else 1.0
        self.c, self.s = [
            np.bincount(self.code, weights=r * q, minlength=len(self.X)) / self.n
            for r in [self.event, 1 - self.event]
        ]

    def __call__(self, b):
        if np.max(abs(b)) > 60:
            return 1e12 + float(b @ b), 2 * b
        intensity = np.exp(self.X @ b) * self.dt
        loss = self.s @ intensity - self.c @ np.log(-np.expm1(-intensity))
        ratio = intensity / np.expm1(np.minimum(700.0, intensity))
        return loss, (self.s * intensity - self.c * ratio) @ self.X


def rate70(b):
    return np.mean(np.exp([b[0] + b[2] / 2, b[0] - b[2] / 2]))


def bootstrap_mle(d, B, nfam, sd, func=False):
    n = d.pid.nunique()
    out = np.full((B + 1, 9 if func else 3), np.nan)
    if func:
        info = describe(d)
        cells = [d.loc[d[k].gt(0), "pid"].nunique() for k in ["n01", "n10"]]
    else:
        cells = [d.loc[d.transition.eq(a), "pid"].nunique() for a in [0, 1]]
        info = dict(
            people=N(n),
            intervals=N(len(d)) if n >= 10 else "<10",
            events=N(d.transition.sum()) if min(cells) >= 10 else "<10",
        )
    if min([n] + cells) < 10:
        return out, dict(**info, status="insufficient")
    if func:
        obj = Likelihood(d)
        ini = INITIAL[: 9 if obj.h else 6]
    else:
        obj = BinaryRate(d)
        ini = np.array([np.log(-np.log1p(-d.transition.mean()) / d.dt.mean()), 0.0, 0.0])
    x, ok = solve(obj, ini)
    if not ok:
        x, ok = solve(obj, ini, precondition(obj, ini))
    if not ok or np.max(abs(x.jac)) >= 1e-7:
        return out, dict(**info, status="point_failed")
    norms = [float(np.max(abs(x.jac)))]
    diagnostic = check_gradient(obj, x.x)
    H = precondition(obj, x.x)
    out[0] = values(x.x)[:9] if func else x.x
    for k in range(B):
        obj.set_weights(weights(sd, k, nfam))
        if not func and min(obj.c.sum(), obj.s.sum()) <= 0:
            continue
        r, ok = solve(obj, x.x, H, True)
        if ok and np.max(abs(r.jac)) >= 8.0e-8:
            from scipy.optimize import minimize

            r = minimize(obj, r.x, jac=True, method="BFGS", options=dict(gtol=1.0e-8, hess_inv0=H))
        if ok and np.max(abs(r.jac)) < 1e-7 and np.max(abs(r.x)) < 40:
            norms.append(float(np.max(abs(r.jac))))
            out[k + 1] = values(r.x)[:9] if func else r.x
            if func and obj.z[5].sum() + obj.z[6].sum() < 10:
                out[k + 1, 6:] = np.nan
    info["logLik"] = -x.fun * len(d)
    return out, quality(info, norms, diagnostic, B)
