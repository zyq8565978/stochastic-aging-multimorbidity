"""Construct disjoint landmark windows. Landmark windows do not require future return."""

import numpy as np
import pandas as pd

from src.harmonization.cohort_setup import morbidity, setup
from src.harmonization.exposures import SPECS
from src.harmonization.panel_builder import N
from src.harmonization.vital_mortality import MAIN, ROOT, _get, _key

GROUPS = ["Low_Low", "Low_High", "High_Low", "High_High"]
BLOCKS = {
    "hrs": [(5, 15)],
    "elsa": [(1, 9)],
    "share": [(1, 2), (4, 8)],
    "charls": [(1, 5)],
    "mhas": [(1, 2), (3, 5)],
}


def ratio(n, d):
    assert 0 <= n <= d
    if d < 10:
        return "<10"
    if n < 10:
        return "<10 valid"
    if d - n < 10:
        return "<10 complement"
    return float(n / d)


def describe(x, n):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 10 or n < 10:
        return {k: "<10" for k in ("mean", "q25", "median", "q75")}
    return dict(
        mean=float(np.mean(x)),
        q25=float(np.quantile(x, 0.25)),
        median=float(np.median(x)),
        q75=float(np.quantile(x, 0.75)),
    )


def prepare(c):
    d, v, I, Y, death, o = setup(c)
    assert len(I) == (14 if c == "mhas" else 15) and np.array_equal(
        o.valid, np.isfinite(Y).sum(1) >= 12
    )
    assert sorted(v.wave.unique()) == [w for a, b in BLOCKS[c] for w in range(a, b + 1)]
    key = MAIN[c][1]
    dep, mx, cut, _ = SPECS[c]
    scores = _get(ROOT / "core" / (c + ".parquet"), [key, "wave", dep])
    scores.index = pd.MultiIndex.from_arrays([_key(scores[key.lower()], c), scores.wave])
    idx = pd.MultiIndex.from_arrays([_key(v.person, c), v.wave])
    assert scores.index.is_unique and idx.is_unique and idx.isin(scores.index).all()
    y = pd.to_numeric(scores[dep].reindex(idx), errors="coerce").to_numpy(float)
    v["score"] = np.where((y >= 0) & (y <= mx), y, np.nan)
    assert np.array_equal(
        v.psy.to_numpy(), np.where(v.score.notna(), v.score.ge(cut), np.nan), equal_nan=True
    )
    v["f"] = v.f.where(o.valid)
    dx = v[morbidity(c)].to_numpy()
    lo = np.nansum(dx, 1)
    hi = lo + np.isnan(dx).sum(1)
    v["dxlo"] = lo
    v["dxhi"] = hi
    v["dxcat"] = np.where(np.minimum(lo, 4) == np.minimum(hi, 4), np.minimum(lo, 4), np.nan)
    assert not (v.groupby("pid").dxlo.diff() < 0).any()
    assert ((v.cog_positive.isna()) | v.cog_positive.isin([0, 1])).all()
    return v, I, Y, death, o


def make(c, v, death, o, length, cap=None):
    assert length in (3, 4)
    if cap is None:
        cap = max(b for a, b in BLOCKS[c])
    plan = [w for a, b in BLOCKS[c] for w in range(a, min(cap, b) - length + 2)]
    wave = v.wave.to_numpy()
    pid = v.pid.to_numpy()
    age = v.age.to_numpy()
    psy = v.psy.to_numpy()
    t0 = np.flatnonzero(np.isin(wave, plan) & o.adj & o.valid & np.isfinite(psy))
    t1 = t0 + 1
    ok = (age[t1] >= 50) & np.isfinite(age[t1]) & o.valid[t1] & np.isfinite(psy[t1])
    if c == "elsa":
        ok &= v.entry.to_numpy()[t1] <= 89
    unknown = int((ok & (v.dxlo.to_numpy()[t1] < 2) & (v.dxhi.to_numpy()[t1] >= 2)).sum())
    ok &= v.dxlo.to_numpy()[t1] >= 2
    t0 = t0[ok]
    t1 = t1[ok]
    # Earliest eligible block per person, then earliest start after the scheduled end.
    chosen = np.zeros(len(t1), bool)
    last_person = -1
    end = -1
    for j, (who, w) in enumerate(zip(pid[t0], wave[t0])):
        if who != last_person or w > end:
            chosen[j] = True
            last_person = who
            end = w + length - 1
    group = np.asarray(GROUPS)[(2 * psy[t0] + psy[t1]).astype(int)]
    audit = dict(
        planned_starts=[int(k) for k in plan],
        n_eligible_before_disjoint=N(len(t1)),
        n_eligible_people=N(np.unique(pid[t1]).size),
        n_windows=N(int(chosen.sum())),
        n_skipped_overlap=N(int((~chosen).sum())),
        n_ambiguous_threshold_excluded=N(unknown),
    )
    cand = {g: N(int((group == g).sum())) for g in GROUPS}
    i = t1[chosen]
    r = pid[i]
    w = wave[i]
    assert len(np.unique(r)) == len(np.unique(pid[t1]))
    assert (np.diff(w)[np.diff(r) == 0] >= length).all()
    assert np.all((pid[i - 1] == r) & (wave[i - 1] == w - 1))
    dd, exact, _ = death
    died = np.isfinite(dd)
    diag = o.data.dt.to_numpy()
    assert not np.any(died & o.adj)

    def nxt(k):
        live = (k >= 0) & o.adj[k.clip(min=0)]
        dest = np.where(live, k + 1, -1)
        gap = np.where(live, diag[k.clip(min=0)], np.nan)
        assert np.all(gap[live] > 0)
        if c in ["share", "mhas", "charls"]:
            assert np.all((gap[live] >= 0.5) & (gap[live] <= 4.5))
        return dest, gap

    u, dt = nxt(i)
    flags = died[i]
    de = flags & exact[i]
    short = flags & (np.round(dd[i], 8) < 0.5)
    t = pd.DataFrame(
        dict(
            pid=r,
            group=group[chosen],
            i0=i - 1,
            i1=i,
            i2=u,
            w0=w - 1,
            w1=w,
            w2=w + 1,
            dt01=diag[i - 1],
            dt12=dt,
            dead=flags,
            early=short,
            early_exact=short & de,
            exact=de,
            valid2=(u >= 0) & o.valid[u.clip(min=0)],
        )
    )
    t["interview2_time_fail"] = (
        (u < 0)
        & ~flags
        & (pid[np.minimum(i + 1, len(v) - 1)] == r)
        & (wave[np.minimum(i + 1, len(v) - 1)] == w + 1)
    )
    t["scored2"] = (u >= 0) & np.isfinite(psy[u.clip(min=0)])
    if length == 4:
        a, dt23 = nxt(u)
        dead3 = (u >= 0) & died[u.clip(min=0)]
        t["i3"] = a
        t["w3"] = w + 2
        t["dt23"] = dt23
        t["dt13"] = dt + dt23
        t["dead3"] = flags | dead3
        t["valid3"] = (a >= 0) & o.valid[a.clip(min=0)]
        t["t3_above"] = t.valid3 & (v.f.to_numpy()[a.clip(min=0)] >= 0.20)
        t["midcomplete"] = t.valid2 & t.scored2
        assert not (t.dead3 & (t.i3 >= 0)).any()
        assert not ((u < 0) & (a >= 0)).any()
    for j in range(length):
        ix = t["i" + str(j)].to_numpy()
        ok = ix >= 0
        assert np.all(pid[ix[ok]] == r[ok]) and np.all(wave[ix[ok]] == w[ok] + j - 1)
    assert not (t.dead & (t.i2 >= 0)).any()
    assert not (t.w0 + length - 1 > cap).any()
    if c == "mhas" and length == 4:
        assert len(t) == 0 and not plan
    return t, audit, cand


def aggregate(c, scope, v, Y, t, length, g, cand):
    w = t if g == "All" else t.loc[t.group.eq(g)]
    n = len(w)
    people = w.pid.nunique()
    out = dict(
        cohort=c,
        scope=scope,
        window=length,
        group=g,
        status="no_contiguous_four_wave_block"
        if c == "mhas" and length == 4
        else "eligible_calendar",
        n_people=N(people),
        n_windows=N(n),
        n_candidates_before_disjoint=cand,
    )
    if people < 10:
        assert not n and c == "mhas" and length == 4
        return out
    idx = w.i1.to_numpy()
    i0 = w.i0.to_numpy()
    i2 = w.i2.to_numpy()
    f = v.f.to_numpy()[idx]
    dx = v.dxcat.to_numpy()[idx]
    cog = v.cog_positive.to_numpy()[idx]
    assert np.isfinite(f).all() and np.all(np.isnan(dx) | (dx >= 2))

    def record(name, mask, rate=True):
        mask = np.asarray(mask, bool)
        ct = int(mask.sum())
        uc = w.pid.to_numpy()
        ok = np.unique(uc[mask]).size >= 10
        out["n_" + name] = N(ct) if ok else "<10"
        if rate:
            out["rate_" + name] = (
                ratio(ct, n)
                if ok and np.unique(uc[~mask]).size >= 10
                else ("<10 valid" if not ok else "<10 complement")
            )

    out.update({"f1_" + k: x for k, x in describe(f, people).items()})
    for label, mask in [
        ("f1_any", f > 0),
        ("f1_ge020", f >= 0.20),
        ("cog1_positive", cog == 1),
        ("cog1_missing", ~np.isfinite(cog)),
        ("dx1_2", dx == 2),
        ("dx1_3", dx == 3),
        ("dx1_4plus", dx == 4),
        ("dx1_unknown", np.isnan(dx)),
        ("t2_alive_f_valid", w.valid2),
        ("t2_dead", w.dead),
        ("t2_early_lt_05", w.early),
        ("t2_early_exact_lt_05", w.early_exact),
        ("t2_death_exact", w.exact),
        ("t2_death_interval", w.dead & ~w.exact),
        ("t2_alive_f_missing", (i2 >= 0) & ~w.valid2),
        ("t2_time_ineligible", w.interview2_time_fail),
        ("t2_absent_unconfirmed", (i2 < 0) & ~w.dead & ~w.interview2_time_fail),
        ("t2_missing_or_unresolved", ~w.valid2 & ~w.dead),
        ("t2_observed_or_dead", (i2 >= 0) | w.dead),
        ("t2_valid_f_or_dead", w.valid2 | w.dead),
        ("t2_symptoms_valid", w.scored2),
        ("t2_score_f_valid", w.scored2 & w.valid2),
    ]:
        record(label, mask)
    out["rate_cog1_positive_if_known"] = ratio(int((cog == 1).sum()), int(np.isfinite(cog).sum()))
    assert int(w.valid2.sum() + w.dead.sum() + (~w.valid2 & ~w.dead).sum()) == n
    for key in ["dt01", "dt12"] if length == 3 else ["dt01", "dt12", "dt13"]:
        out.update(
            {
                key + "_" + k: x
                for k, x in describe(w[key], w.loc[w[key].notna(), "pid"].nunique()).items()
            }
        )
    if length == 4:
        low = w.valid3 & ~w.t3_above
        lost = ~w.valid3 & ~w.dead3
        assert sum(int(m.sum()) for m in [low, w.t3_above, w.dead3, lost]) == n
        for name, mask in [
            ("t3_alive_below", low),
            ("t3_alive_ge020", w.t3_above),
            ("dead_by_t3", w.dead3),
            ("dead_t2_to_t3", w.dead3 & ~w.dead),
            ("t3_unresolved", lost),
            ("t3_alive_f_missing", (w.i3 >= 0) & ~w.valid3),
            ("t3_alive_adjacent", w.i3 >= 0),
            ("t3_live_gap_3_to_under_5", w.dt13.round(8).ge(3) & (w.dt13.round(8) < 5)),
            ("t3_valid_gap_3_to_under_5", w.valid3 & w.dt13.round(8).ge(3) & (w.dt13.round(8) < 5)),
            (
                "t3_valid_live_two_decisions_gap_3_to_under_5",
                w.midcomplete & w.valid3 & w.dt13.round(8).ge(3) & (w.dt13.round(8) < 5),
            ),
            ("two_step_evaluable", w.dead | (w.midcomplete & (w.dead3 | w.valid3))),
            ("two_decisions_t3_known", w.midcomplete & (w.valid3 | w.dead3)),
        ]:
            record(name, mask)
        return out
    a, b = Y[i0], Y[idx]
    z = np.where((i2 >= 0)[:, None], Y[i2.clip(min=0)], np.nan)
    valid = w.valid2.to_numpy()[:, None]
    person = w.pid.to_numpy()

    def itemcount(m):
        return N(m.sum()) if np.unique(person[m.any(axis=1)]).size >= 10 else "<10"

    def itemrate(m, b):
        if itemcount(m) == "<10":
            return "<10 valid"
        if itemcount(b & ~m) == "<10":
            return "<10 complement"
        return ratio(int(m.sum()), int(b.sum()))

    for start, end, label, verb in [
        (0, 1, "new", "recovered"),
        (1, 1, "persistent", "recovered"),
        (0, 0, "stable_healthy", "incident"),
        (1, 0, "just_recovered", "recurrent"),
    ]:
        hist = (a == start) & (b == end)
        avail = hist & np.isfinite(z)
        at = avail & valid
        ev = at & (z == 1 - end)
        out["n_" + label + "_items"] = itemcount(hist)
        out["n_" + label + "_paired"] = itemcount(at)
        out["n_" + label + "_" + verb] = itemcount(ev)
        out["rate_" + label + "_" + verb] = itemrate(ev, at)
        out["n_" + label + "_any_measured_pair"] = itemcount(avail)
        out["n_" + label + "_" + verb + "_any_measured"] = itemcount(avail & (z == 1 - end))
        out["rate_" + label + "_" + verb + "_any_measured"] = itemrate(
            avail & (z == 1 - end), avail
        )
        assert ev.sum() <= at.sum() <= avail.sum() <= hist.sum()
    out["n_t1_difficult_unknown_t0_items"] = itemcount((b == 1) & ~np.isfinite(a))
    out["n_t1_healthy_unknown_t0_items"] = itemcount((b == 0) & ~np.isfinite(a))
    return out
