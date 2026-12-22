"""Whitelist extraction and interval construction. No persistent person-level tables."""

from src.config import manifest
import numpy as np
import pandas as pd
from src.harmonization import vital_mortality as vital
from src.harmonization.vital_mortality import _get, _key, _one, ROOT

COHORTS = ["hrs", "elsa", "share", "charls", "mhas"]
FUNC = "dressa batha eata beda toilta medsa shopa moneya mealsa phonea chaira stoopa armsa dimea climsa".split()
FIELDS = {
    "hrs": "hhhid ragey_b iwendy iwendm",
    "elsa": "hhidc agey iwindy iwindm",
    "charls": "householdID age iwy iwm",
    "share": "hhidc agey iwy iwm",
    "mhas": "hhidc agey iwy iwm",
}


def N(n):
    return int(n) if n >= 10 else "<10"


def rate(n, d):
    return float(n / d) if min(n, d - n) >= 10 else None


def read(c):
    src, key = vital.MAIN[c]
    fields = FIELDS[c].lower().split()
    items = [s for s in FUNC if c != "mhas" or s != "phonea"]
    z = _get(ROOT / "core" / f"{c}.parquet", [key, "wave", *fields, *items])
    v = z.rename(
        columns=dict(zip([key.lower(), *fields], ["person", "family", "age", "year", "month"]))
    )
    v = v.sort_values(["person", "wave"], ignore_index=True)
    for col in ["age", "year", "month", *items]:
        v[col] = pd.to_numeric(v[col], errors="coerce").astype(float)
    v["wave"] = v.wave.astype(int)
    if v.duplicated(["person", "wave"]).any() or v.person.isna().any():
        raise ValueError("invalid keys")
    v["pid"] = pd.factorize(v.person)[0]
    # Keep each participant in exactly one baseline household over all waves.
    fam = v.family.astype("string").str.strip().replace({"": pd.NA, ".": pd.NA})
    if c == "elsa":
        fam = v.wave.astype("string") + "_" + fam
    first = fam.groupby(v.pid).transform("first")
    v["cluster"] = pd.factorize(first.fillna("single_" + v.pid.astype("string")))[0]
    if c in ["mhas", "hrs"]:
        pa = manifest()
        flds = (
            {i: f"r{i}agem_e" for i in range(5, 16)} if c == "hrs" else {1: "r1agey", 2: "r2agey"}
        )
        raw = _get(pa[src], [key, *flds.values()])
        z = _one(raw, key, c, _key(v.person, c))
        for wave, k in flds.items():
            a = pd.to_numeric(z[k], errors="coerce").to_numpy(float) / (12 if c == "hrs" else 1)
            ok = v.wave.eq(wave).to_numpy() & (a > 0) & (a < 120)
            v.loc[ok, "age"] = a[ok]
    v["age"] = v.age.where(v.age.between(1, 119))
    v["date"] = (
        v.year.where(v.year.between(1990, 2025))
        + (v.month.where(v.month.between(1, 12)) - 0.5) / 12
    )
    v["entry"] = v.groupby("pid")["age"].transform("first")
    if c == "elsa":
        inferred = v.entry + v.date - v.groupby("pid")["date"].transform("first")
        k = (v.age >= 90) & (inferred >= 90) & (v.entry <= 89)
        v.loc[k, "age"] = inferred[k]
    for s in items:
        v[s] = v[s].where(v[s].isin([0, 1]))
    return v, items


class Intervals:
    def __init__(self, c, v, Y, death, full=False, bridge=False):
        w = v.wave.to_numpy()
        a = v.age.to_numpy()
        p = v.pid.to_numpy()
        nex = np.arange(len(v)) + 1
        nex[-1] = 0
        gap = w[nex] - w
        adj = (p[nex] == p) & (gap == 1)
        if bridge and c == "share":
            adj |= (p[nex] == p) & (w == 2) & (w[nex] == 4)
        if c == "mhas":
            adj &= w != 2
        t = v.date.to_numpy()
        dt = np.round((t[nex] - t) * 12) / 12
        dd, exact, _ = death
        dead = np.isfinite(dd)
        if np.any(dead & adj):
            raise ValueError("ambiguous alive")
        if c in ["charls", "mhas", "share"]:
            adj &= (dt >= 0.5) & (dt <= 4.5)
        adj &= np.isfinite(dt) & (dt > 0)
        n = np.isfinite(Y).sum(1)
        self.n = n
        f = np.nansum(Y, axis=1) / np.maximum(1, n)
        self.f = f
        self.adj = adj
        L = Y
        R = Y[nex]

        def count(x, y):
            return np.sum((L == x) & (R == y), axis=1) * adj

        z00, z01, z10, z11 = [count(x, y) for x, y in [(0, 0), (0, 1), (1, 0), (1, 1)]]
        limit = 1 if full else int(np.ceil(0.8 * Y.shape[1]))
        self.valid = n >= limit
        self.eligible = (dead | (z00 + z01 + z10 + z11 > 0)) & self.valid & np.isfinite(a)
        if c == "elsa":
            self.eligible &= v.entry.le(89).to_numpy()
        self.data = pd.DataFrame(
            dict(
                pid=p,
                cluster=v.cluster.to_numpy(),
                age=a,
                f=f,
                w=w,
                dt=np.where(dead, dd, dt),
                dead=dead,
                exact=dead & exact,
                surv=(w < 6) if c == "elsa" else np.ones(len(w), bool),
                n00=z00,
                n01=z01,
                n10=z10,
                n11=z11,
                complete_end=self.valid[nex] | dead,
            )
        )

    def frame(self, lo=1, hi=16, age=50):
        d = self.data
        return d.loc[self.eligible & (d.w >= lo) & (d.w < hi) & (d.age >= age)].copy()


def describe(d):
    s = ~d.dead
    return dict(
        people=N(d.pid.nunique()),
        intervals=N(len(d)),
        visits=N(s.sum()),
        deaths=N(d.dead.sum()),
        exact=N(d.exact.sum()),
        interval_deaths=N((d.dead & ~d.exact).sum()),
        age70_85=N(d.age.between(70, 85).sum()),
        visits70_85=N((s & d.age.between(70, 85)).sum()),
        median_dt=float(d.loc[s, "dt"].median()) if s.sum() >= 10 else None,
    )
