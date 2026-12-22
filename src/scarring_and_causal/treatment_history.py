"""Landmark eligibility and exposure histories. Microdata exist only in RAM."""

import numpy as np
import pandas as pd

from src.harmonization.runtime_utils import load, seed
from src.harmonization.vital_mortality import MAIN, ROOT, _get, _key
from src.stochastic_dynamics.ode_model import weights

from .covariates import FIELDS, _share_smoking, _wide
from .paths import WORK
from .three_wave_windows import SPECS, make, morbidity, prepare

CASES = [
    ("hrs", 2),
    ("hrs", 4),
    ("share", 2),
    ("share", 4),
    ("elsa", 2),
    ("elsa", 4),
    ("elsa9", 2),
    ("elsa9", 4),
    ("charls", 2),
    ("charls_w5", 2),
    ("charls", 4),
    ("mhas", 2),
]


def specs(code):
    return ["main", "lag"] + ([] if code in ("charls", "charls_w5", "elsa9") else ["behavior"])


def data(code, h):
    c = code.removesuffix("_w5").rstrip("9")
    v, I, Y, death, o = prepare(c)
    cap = 6 if code == "elsa" else None
    w, info, _ = make(c, v, death, o, 3 if h == 2 else 4, cap)
    support = load(WORK / "landmark_support.json")
    scope = {"elsa": "W1-6", "elsa9": "W1-9"}.get(code, "full")
    old = next(
        r
        for r in support["history"]
        if (r["cohort"], r["scope"], r["window"], r["group"])
        == (c, scope, 3 if h == 2 else 4, "All")
    )
    assert old["n_windows"] == len(w) and old["n_people"] == w.pid.nunique()
    assert old["n_t2_dead"] == w.dead.sum()
    if code == "charls" and h == 2:
        # This is a planned-wave restriction. Never require a live t2 visit.
        w = w.loc[w.w2.le(4)].copy()
        restricted = make(c, v, death, o, 3, 4)[0]
        assert w[["i0", "i1"]].equals(restricted[["i0", "i1"]].set_axis(w.index))
        assert set(w.w2) == {3, 4}
    key = MAIN[c][1]
    mar, size, _, _, act = FIELDS[c]
    money = SPECS[c][3]
    s = _get(ROOT / "core" / f"{c}.parquet", [key, "wave", mar, size, *act, "smoken", money])
    s.index = pd.MultiIndex.from_arrays([_key(s[key.lower()], c), s.wave])
    idx = pd.MultiIndex.from_arrays([_key(v.person, c), v.wave])
    assert s.index.is_unique and idx.isin(s.index).all()
    s = s[[mar, size, *act, "smoken", money]].reindex(idx).astype(float).reset_index(drop=True)
    v["marriage"] = s[mar].where(s[mar].isin(range(1, 9)))
    v["alone"] = np.where(s[size].ge(1), s[size].eq(1), np.nan)
    v["smoking"] = s.smoken.where(s.smoken.isin([0, 1]))
    if c == "share":
        known = _share_smoking(v, s, idx)
        v.loc[known & v.smoking.isna(), "smoking"] = 0.0
        v["smoke_derived"] = (known & ~s.smoken.isin([0, 1])).astype(float)
    if c in ("hrs", "mhas"):
        v["act"] = s[act[0]].where(s[act[0]].isin([0, 1]))
        if c == "hrs":
            alt = _wide(c, v, {5: "r5vigact", 6: "r6vigact"})
            v.loc[v.wave.lt(7), "act"] = np.where(np.isin(alt, [0, 1]), alt, np.nan)[v.wave.lt(7)]
    elif c in ("elsa", "share"):
        # Keep each observed ordinal frequency code without presuming equal dose units.
        for k, name in enumerate(act):
            v["act" + str(k)] = s[name].where(s[name].isin(range(2, 6)))
    # Freeze original cohort tertile cutoffs. The person's record is the
    # first valid-index visit at age 50+ regardless of future follow-up.
    legacy = o.eligible & v.age.ge(50).to_numpy()
    prior = s[money].where(np.isfinite(s[money]))
    isfirst = legacy & ~v.pid.where(legacy).duplicated().to_numpy()
    c1, c2 = prior.loc[isfirst].quantile([1 / 3, 2 / 3]).to_numpy()
    tiers = (1.0 + prior.gt(c1).astype(float) + prior.gt(c2).astype(float)).where(prior.notna())
    assert np.allclose(tiers.loc[isfirst], v.wealth.loc[isfirst], equal_nan=True)
    at = v.age.ge(50).to_numpy() & o.valid
    if c == "elsa":
        at &= v.entry.le(89).to_numpy()
    at = at & ~v.pid.where(at).duplicated().to_numpy()
    tier = pd.Series(tiers[at].to_numpy(), index=v.pid[at].to_numpy())
    first_wave = pd.Series(v.wave[at].to_numpy(), index=v.pid[at].to_numpy())
    assert np.all(w.pid.map(first_wave).to_numpy() <= w.w1.to_numpy())
    v["wealth_pre"] = v.pid.map(tier).where(v.wave >= v.pid.map(first_wave))
    if c == "elsa":
        from .bathing import fix

        v["badl"] = np.sum(fix(v, Y), axis=1)
    else:
        v["badl"] = np.sum(Y[:, :5], axis=1)
    return v, Y, w


def matrix(cols):
    Z = np.column_stack(cols).astype(float)
    keep = Z.std(axis=0) > 1.0e-10
    Z = Z[:, keep]
    # Continuous variables pre-scaled, binary features retained in their original units.
    assert np.isfinite(Z).all()
    return np.ascontiguousarray(np.column_stack([np.ones(len(Z)), Z - Z.mean(0)]))


class Stage:
    def __init__(self, code, v, Y, w, j, spec, last, outcomes):
        c = code.removesuffix("_w5").rstrip("9")
        self.last = last
        self.j = j
        self.c = c
        self.spec = spec
        self.size = len(w)
        loc = [w["i" + str(k)].to_numpy(int) for k in range(j + 2)]
        assert min(np.min(a) for a in loc[:-1]) >= 0

        def field(k, key):
            return v[key].to_numpy(float)[loc[k]]

        data = []

        def add(x, cat=False):
            x = np.asarray(x)
            valid = np.isfinite(x)
            if not valid.all():
                data.append(~valid)
            if not valid.any():
                return
            if cat:
                for a in np.unique(x[valid])[1:]:
                    data.append(x == a)
            else:
                data.append(np.where(valid, x, np.mean(x[valid])))

        self.wave = field(j, "wave").astype(int)
        add(self.wave, True)
        age = (field(j, "age") - 70) / 10
        add(age)
        add(age * age)
        add(field(j, "sex"))
        add(field(j, "edu"), True)
        add(field(1, "wealth_pre"), True)
        for key in ("marriage", "alone"):
            for u in range(1, j + 1):
                add(field(u, key), True)
        if j == 2:
            base_age = (field(1, "age") - 70) / 10
            add(base_age)
            add(base_age**2)
        for u in [1] if j == 1 else [1, 2]:
            add(field(u, "dxcat"), True)
            for key in morbidity(c):
                add(field(u, key))
        t = j - 1 if spec == "lag" else j
        # A single baseline stratum at both decisions, even for the lag check.
        f1 = field(1, "f")
        assert np.isfinite(f1).all()
        self.strat = (f1 >= 0.2).astype(float)
        self.mixed = bool(np.ptp(self.strat))
        if self.mixed:
            add(self.strat)
            add(self.strat * ((f1 - 0.2) * 4))
            add(self.strat * ((field(1, "age") - 70) / 10))
        for u in range(t + 1):
            add(field(u, "f") * 4)
            add(field(u, "badl") / 3)
            add(field(u, "recall") / 10)
            add(field(u, "cog_positive"))
            if u:
                a = Y[loc[u - 1]]
                b = Y[loc[u]]
                ok = np.isfinite(a) & np.isfinite(b)
                total = ok.sum(1)
                for k in (1, 0):
                    add(
                        np.where(
                            total > 0, ((a == k) & (b == 1)).sum(1) / np.maximum(total, 1), np.nan
                        )
                        * 4
                    )
        if spec == "behavior":
            for k in ["smoking", "smoke_derived", "act", "act0", "act1"]:
                if k in v:
                    for u in range(1, j + 1):
                        add(field(u, k), True)
        _, self.mx, self.cut, _ = SPECS[c]
        for u in range(j):
            add(field(u, "psy"))
            add(field(u, "score") / self.mx)
        self.prev = field(j - 1, "psy")
        self.score = field(j, "score")
        self.low = 1.0 - field(j, "psy")
        self.drop = 3 if c == "charls" else 1
        assert np.isfinite(self.score).all() and np.array_equal(self.score, np.rint(self.score))
        assert np.all((self.score < self.cut) == self.low)
        self.changed = np.where(self.low == 0, np.maximum(0, self.score - self.drop), self.score)
        self.support = bool(np.isin(self.changed, np.unique(self.score)).all())
        assert self.support
        self.cells = (self.prev * 2 + self.strat).astype(int)
        if self.mixed:
            add(self.prev * self.strat)
        self.H = matrix(data)
        if self.mixed:
            for check in [
                self.strat,
                self.strat * ((f1 - 0.2) * 4),
                self.strat * ((field(1, "age") - 70) / 10),
            ]:
                assert any(
                    np.allclose(X, check - check.mean(), atol=1.0e-12, rtol=0) for X in self.H.T
                )
        self.mod = np.ascontiguousarray(np.column_stack([np.ones(len(w)), self.prev, self.strat]))
        self.bin = self.mod * self.low[:, None]
        self.X = np.ascontiguousarray(np.column_stack([self.H, self.bin]))
        # Keep the specified binary treatment in IPSI and retention. The smooth
        # score outcome regressions below never receive the current binary.
        x = self.score / self.mx
        self.C = np.ascontiguousarray(np.column_stack([self.X, x, x * x]))
        self.U = np.ascontiguousarray(np.column_stack([self.H, self.basis(self.score)]))
        self.Ushift = self.U.copy()
        self.Ushift[:, -8:] = self.basis(self.changed)
        assert np.array_equal(self.Ushift[self.low == 1], self.U[self.low == 1])
        assert self.U.shape[1] == self.H.shape[1] + 8
        self.dead = (w.dead if j == 1 else w.dead3).to_numpy(bool)
        z = loc[-1]
        idx = z.clip(min=0)
        assert not np.any(self.dead & (z >= 0))
        if not last:
            self.reach = w.scored2.to_numpy(bool)
            self.obs = [self.reach]
        else:
            self.obs = []
            self.Y = []
            for target in outcomes:
                f = v["badl" if target == "BADL" else "f"].to_numpy(float)[idx]
                ok = (z >= 0) & np.isfinite(f)
                self.obs.append(ok)
                self.Y.append(
                    np.column_stack(
                        [ok & (f >= (1 if target == "BADL" else 0.2)), self.dead]
                    ).astype(float)
                )
            self.Y = np.stack(self.Y, axis=1)
        self.n = len(self.low)

    def basis(self, score):
        x = score / self.mx
        cell = np.eye(4)[self.cells]
        return np.column_stack([cell * x[:, None], cell * (x * x)[:, None]])


class Design:
    def __init__(self, code, h, v, Y, w, spec):
        self.code = code
        self.h = h
        self.spec = spec
        self.c = code.removesuffix("_w5").rstrip("9")
        self.outcomes = (["BADL"] if h == 4 else ["F"]) if code == "charls" else ["F", "BADL"]
        self.ncluster = int(v.cluster.max() + 1)
        self.cluster = v.cluster.to_numpy(int)[w.i1.to_numpy()]
        self.group = v.f.to_numpy()[w.i1.to_numpy()] >= 0.2
        self.targets = np.ones((len(w), 1))
        self.s = Stage(code, v, Y, w, 1, spec, h == 2, self.outcomes)
        self.t = (
            Stage(code, v, Y, w.loc[w.scored2], 2, spec, True, self.outcomes) if h == 4 else None
        )
        assert (self.targets.sum(0) > 10).all()

    def freq(self, i):
        return (
            np.ones(len(self.cluster))
            if i == 0
            else weights(seed(self.c), i - 1, self.ncluster)[self.cluster].astype(float)
        )
