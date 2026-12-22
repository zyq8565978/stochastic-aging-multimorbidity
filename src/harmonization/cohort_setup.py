"""Construct current and cumulative disease states in memory. No identifiable records are serialized."""

import numpy as np
import pandas as pd
from src.harmonization.runtime_utils import N, base, describe, seed
from src.harmonization.exposures import classify, _groups
from src.harmonization.multimorbidity_design import _norm
from src.stochastic_dynamics.ode_model import weights as weights

CORE = ["S0_clean", "G1", "PP_2+", "PC_2+", "G3_2+"]
STATES = CORE + ["S0_iso", "PP_1", "PC_1", "P1_both", "P0_both"]
PRIMARY = ["overall"] + CORE + ["G0", "G2"]
LOW = ["PP_1", "PC_1", "P1_both"]
DX = "hibpe diabe cancre lunge hearte stroke arthre".split()


def morbidity(c):
    return [k for k in DX if c != "mhas" or k != "hearte"]


def codes(n, p, cog):
    a = np.full(len(n), "Unknown", dtype=object)
    none = (p == 0) & (cog == 0)
    p1 = (p == 1) & (cog == 0)
    c1 = (p == 0) & (cog == 1)
    both = (p == 1) & (cog == 1)
    a[(n <= 1) & none] = "S0_clean"
    a[(n >= 2) & none] = "G1"
    a[(n == 0) & (p1 | c1)] = "S0_iso"
    a[(n == 1) & p1] = "PP_1"
    a[(n == 1) & c1] = "PC_1"
    a[(n >= 2) & p1] = "PP_2+"
    a[(n >= 2) & c1] = "PC_2+"
    a[(n == 1) & both] = "P1_both"
    a[(n == 0) & both] = "P0_both"
    a[(n >= 2) & both] = "G3_2+"
    return a


def assignment(dis, p, cog):
    lo = np.nansum(dis, 1)
    hi = lo + np.isnan(dis).sum(1)
    a = codes(lo, p, cog)
    b = codes(hi, p, cog)
    return np.where(a == b, a, "Unknown")


def setup(c):
    v, I, Y, death, o = base(c)
    d = o.frame()
    at = v.index.isin(d.index)
    x, raw, six, p, p4, mem, repairs, q = classify(c, v, at, provide=True)
    age = v.age.to_numpy(float)
    edu = x.edu.to_numpy(float)
    n = int(v.cluster.max() + 1)
    ix = np.random.default_rng(seed(c) + 4117).permutation(n)[: round(0.2 * n)]
    test = v.cluster.isin(ix).to_numpy()
    norm = lambda e, ok: _norm(mem, age, e, v, ok)
    cog, _, ref = norm(edu, at)
    train, _, ref2 = norm(edu, at & ~test)
    keep = at & np.isfinite(mem) & (age >= 50) & (age < 65)
    u = mem[keep & ~v.pid.where(keep).duplicated().to_numpy()]
    cut = float(u.mean() - 1.5 * u.std(ddof=1))
    pooled = np.where(np.isfinite(mem), (mem < cut) | (mem <= 1), np.nan)
    assert not v.assign(t=test).groupby("cluster").t.nunique().gt(1).any()
    # A positive diagnosis is retained across later visits. Missing before first positive stays missing.
    ever = pd.DataFrame(raw == 1).groupby(v.pid).cummax().to_numpy()
    dis = np.where(ever, 1.0, raw)
    assert not (pd.Series(ever.sum(1)).groupby(v.pid).diff() < 0).any()
    complete = np.isfinite(dis).all(axis=1)
    x = x[["sex", "edu", "wealth"]].copy()
    x["psy"] = p
    x["cog_positive"] = cog
    x["cog_train"] = train
    x["cog_unstrat"] = pooled
    x["recall"] = mem
    x["group"] = _groups(raw, p, cog)
    x["group_train"] = _groups(raw, p, train)
    x["disease_n"] = np.where(complete, np.nansum(dis, axis=1), np.nan)
    x["test"] = test
    for j, key in enumerate(morbidity(c)):
        x[key] = dis[:, j]
    for key, a in [("state", cog), ("state_train", train), ("state_unstrat", pooled)]:
        x[key] = assignment(dis, p, a)
    x["current_state"] = assignment(raw, p, cog)
    for k in x:
        v[k] = x[k]
    v["f"] = np.where(o.n > 0, o.f, np.nan)
    d = d.join(x)
    d["cohort"] = c
    for col, to in [
        ("state", "next_state"),
        ("state_train", "next_state_train"),
        ("disease_n", "next_n"),
        ("psy", "next_psy"),
        ("cog_positive", "next_cog"),
        ("group", "next_group"),
        ("f", "end_f"),
    ]:
        d[to] = (
            v[col]
            .shift(-1)
            .loc[d.index]
            .where(~d.dead, "Dead" if col.startswith("state") else np.nan)
        )
    d["end_coverage"] = pd.Series(o.n / len(I)).shift(-1).loc[d.index].where(~d.dead)
    info = dict(
        ref=ref,
        ref_train=ref2,
        pooled_cut=cut,
        clusters=N(n),
        test_clusters=N(len(ix)),
        train_clusters=N(n - len(ix)),
        at=describe(d),
        reclassified=N((d.state != d.current_state).sum()),
    )
    d.attrs["info"] = info
    return d, v, I, Y, death, o


def masks(d, train=False):
    s = d.state_train if train else d.state
    g = d.group_train if train else d.group
    ans = {k: s.eq(k) for k in STATES}
    ans.update(
        overall=d.age.ge(50),
        G0=g.between(0, 2),
        G2=g.ge(4),
        PP=g.eq(4),
        PC=g.eq(5),
        P1_cross=s.isin(LOW),
        edu1=d.edu.eq(1),
        edu23=d.edu.ge(2),
    )
    return ans
