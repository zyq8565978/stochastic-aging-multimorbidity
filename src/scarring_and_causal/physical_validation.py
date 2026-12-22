"""Paired grip, gait and survival analyses in disjoint landmark windows."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import expit

from src.config import BOOTSTRAP_REPS, manifest
from src.harmonization.panel_builder import N
from src.harmonization.runtime_utils import dump, error, load, seed, serial
from src.harmonization.vital_mortality import MAIN, ROOT, _get, _key
from src.stochastic_dynamics.ode_model import weights

from . import measurements
from .paths import OUT, WORK
from .pooling import infer
from .three_wave_windows import GROUPS, make, morbidity, prepare

B = BOOTSTRAP_REPS
PLAN = {
    "hrs": [("grip", 4), ("gait", 4)],
    "elsa": [("grip", 4), ("gait", 2)],
    "share": [("grip", 2), ("grip", 4)],
    "charls": [("grip", 2), ("grip", 4), ("gait", 2)],
}
DIST = {"hrs": 98.5 * 0.0254, "elsa": 8 * 0.3048, "charls": 2.50}
REGIONS = ["primary", "ELSA_W1_6", "ELSA_W1_9"]
MODELS = ("adjusted", "ipw")
TARGETS = ("slope", "composite_RD")
COMPARISONS = [(2, 3), (1, 0), (2, 0)]
CSV = "objective_grip_gait_validation.csv"
DRAWS = OUT / "draws"
RHO = 0.5
GAIT_MIN = 0.05
GAIT_MAX = 3.0


def guarded_difference(before, after, persons, homes):
    """Withhold the cleaned count when a small difference is reconstructible."""
    assert not np.any(after & ~before)
    drop = before & ~after

    def safe(m):
        return min(np.unique(persons[m]).size, np.unique(homes[m]).size) >= 10

    assert safe(before)
    if not (safe(drop) and safe(after)):
        return N(before.sum()), "<10", "<10"
    return N(before.sum()), N(drop.sum()), N(after.sum())


def clean_gait(metric):
    return np.where((metric >= GAIT_MIN) & (metric <= GAIT_MAX), metric, np.nan)


def measured(c, v):
    saved = measurements._read(c, v)
    cols = [f"{a}grip{j}" for a in "lr" for j in range(1, 4 if c == "elsa" else 3)]
    key = MAIN[c][1].lower()
    x = _get(
        ROOT / "core" / f"{c}.parquet", [key, "wave", "wspeed", "lgrip", "rgrip", *cols]
    ).sort_values([key, "wave"], ignore_index=True)
    assert np.array_equal(x[key], v.person) and np.array_equal(x.wave, v.wave)
    trials = x[cols].to_numpy(float)
    single = x[["lgrip", "rgrip"]].to_numpy(float)
    raw = np.nanmax(single, axis=1)
    kg = np.where(
        (raw > 0) & (raw <= 100),
        raw,
        np.nanmax(np.where((trials > 0) & (trials <= 100), trials, np.nan), axis=1),
    )
    if c == "elsa":
        # Reassign the combined W8/W9 nurse release to each actual visit.
        native = manifest()
        ids = _get(native["F09004"], [key, "idauniq"])
        ids.index = _key(ids[key], c)
        assert ids.index.is_unique
        links = ids.idauniq.reindex(_key(v.person, c)).reset_index(drop=True)
        fields = [f"mmgs{k}{j}" for k in "dn" for j in range(1, 4)]
        nurse = _get(native["F09121"], ["idauniq", "wave", *fields]).set_index(
            ["idauniq", "wave"], verify_integrity=True
        )
        pick = np.flatnonzero(v.wave.isin([8, 9]))
        ix = pd.MultiIndex.from_arrays([links.iloc[pick], v.wave.iloc[pick]])
        trials = nurse.reindex(ix)[fields].to_numpy(float)
        kg[pick] = np.nanmax(np.where((trials > 0) & (trials <= 100), trials, np.nan), axis=1)
    out = {}
    for typ in set(m for m, h in PLAN[c]):
        val, elig, planned, safety, attempt, *_ = saved[
            "handgrip" if typ == "grip" else "gait_speed"
        ]
        if typ == "grip":
            metric = kg
        else:
            sec = x.wspeed.to_numpy(float)
            metric = np.divide(
                DIST[c], sec, out=np.full(len(v), np.nan), where=(sec > 0) & np.isfinite(sec)
            )
        assert np.array_equal(np.isfinite(metric), val)
        if typ == "gait":
            out["_raw_gait"] = np.where(elig, metric, np.nan)
            metric = clean_gait(metric)
            cleaned = np.isfinite(metric)
            assert np.array_equal(
                cleaned, val & (sec >= DIST[c] / GAIT_MAX) & (sec <= DIST[c] / GAIT_MIN)
            )
            n0, nd, n1 = guarded_difference(val, cleaned, v.pid.to_numpy(), v.cluster.to_numpy())
            out["_gait_qc"] = dict(
                cohort=c,
                n_valid_seconds=n0,
                n_extreme_removed=nd,
                n_valid_after=n1,
                distance_m=DIST[c],
                bounds_check=True,
            )
        out[typ] = (
            np.where(elig, metric, np.nan),
            safety & elig & planned,
            attempt & elig & planned,
        )
    return out


def matrix(c, v, w, base, typ):
    i = w.i1.to_numpy()
    j = w.i0.to_numpy()
    g = pd.Categorical(w.group, categories=GROUPS).codes.astype(int)
    assert np.min(g) >= 0 and len(set(g)) == 4
    age = (v.age.to_numpy()[i] - 70.0) / 10
    z = (base - 30.0) / 10 if typ == "grip" else (base - 0.8) / 0.4
    X = [np.ones(len(i)), *(g == k for k in range(1, 4)), z, age]

    def add(col, ix, cats):
        a = v[col].to_numpy(float)[ix]
        X.extend(a == k for k in cats)
        if not np.isfinite(a).all():
            X.append(~np.isfinite(a))

    add("sex", i, [1])
    add("edu", i, [2, 3])
    add("dxcat", i, [3, 4])
    for k in morbidity(c):
        add(k, i, [1])
    for idx in [j, i]:
        add("cog_positive", idx, [1])
        X.append(4 * (v.f.to_numpy()[idx] - 0.20))
    core = np.ascontiguousarray(np.column_stack(X), dtype=float)
    wave = w.w1.to_numpy()
    extras = [age**2, z**2, *(wave == k for k in np.unique(wave)[1:])]
    prob = np.ascontiguousarray(np.column_stack([core, *extras]), dtype=float)
    assert np.isfinite(prob).all()
    return g, core, prob


def wq(x, w, q, ix=None):
    # Frequency quantile exactly matching linear interpolation after integer replication.
    if ix is None:
        ix = np.argsort(x)
    cum = np.cumsum(w[ix])
    j = (cum[-1] - 1) * np.asarray(q)
    left = np.floor(j)
    a = j - left
    return (1 - a) * x[ix[np.searchsorted(cum, left, side="right")]] + a * x[
        ix[np.searchsorted(cum, np.ceil(j), side="right")]
    ]


def gram(x, w):
    return x.T @ (x * w[:, None])


def logfit(x, y, w, b=None):
    """Damped Newton, raw-column ridge for sparse categories, intercept exempt."""
    if b is None:
        b = np.zeros(x.shape[1])
    ridge = np.full(len(b), RHO)
    ridge[0] = 0.0
    n = w.sum()
    assert n > 0
    for iteration in range(50):
        lp = x @ b
        pr = expit(lp)
        grad = x.T @ (w * (pr - y)) + ridge * b
        err = np.max(abs(grad)) / n
        if err < 1.0e-9:
            return b, pr, err
        hess = gram(x, w * pr * (1 - pr))
        hess.flat[:: len(b) + 1] += ridge
        db = solve(hess, grad, assume_a="pos", check_finite=False)
        if np.max(abs(x @ db)) > 2.0:

            def loss(m, l):
                return w @ (np.logaddexp(0, l) - y * l) + 0.5 * (ridge * m) @ m

            loss0 = loss(b, lp)
            for _ in range(40):
                if loss(b - db, x @ (b - db)) <= loss0 + 1.0e-9:
                    break
                db *= 0.5
        b = b - db
    raise ArithmeticError("objective Newton")


def reg_slope(x, y, w):
    # Exact least squares on the resampled weighted complete pairs.
    G = gram(x, w)
    rhs = x.T @ (w * y)
    coef = np.linalg.lstsq(G, rhs, rcond=1.0e-11)[0]
    assert np.max(abs(G @ coef - rhs)) / w.sum() < 1.0e-8
    return coef


def standardized(x, w, b, binary):
    eta = x[:, 4:] @ b[4:] + b[0]
    out = eta[:, None] + np.r_[0.0, b[1:4]][None, :]
    if binary:
        out = expit(out)
    return (w @ out) / w.sum()


def make_risk(c, v, w, typ, h, obs):
    y, safe, attempt = obs[typ]
    i = w.i1.to_numpy()
    dt = (w.dt12 if h == 2 else w.dt13).to_numpy()
    j = (w.i2 if h == 2 else w.i3).to_numpy()
    death = (w.dead if h == 2 else w.dead3).to_numpy()
    layout = measurements.WAVES[c][int(typ == "gait")]
    schedule = np.isin(w.w1.to_numpy() + h // 2, layout)
    base = np.isfinite(y[i]) & schedule
    if not np.any(base):
        assert c == "charls" and h == 4
        return None
    live = j >= 0
    if h == 4:
        live &= (np.round(dt, 8) >= 3) & (np.round(dt, 8) < 5)
    end = y[j.clip(min=0)]
    paired = live & np.isfinite(end)
    safety = live & ~paired & safe[j.clip(min=0)]
    # No separate reason is inferred from a failed attempt.
    assert not ((death & live) | (paired & safety)).any()
    assert np.all(dt[paired] > 0)
    rawmetric = obs["_raw_gait"] if typ == "gait" else y
    oldbase = np.isfinite(rawmetric[i]) & schedule
    oldpair = oldbase & live & np.isfinite(rawmetric[j.clip(min=0)])
    assert not np.any((base & paired) & ~oldpair)
    if h == 2:
        published = load(WORK / "landmark_support.json")["measurements"]
        scope = "full" if c != "elsa" else ("W1-6" if w.w2.max() == 6 else "W1-9")
        key = "handgrip" if typ == "grip" else "gait_speed"
        for r in published:
            if r["cohort"] == c and r["measure"] == key and r["scope"] == scope:
                sel = oldpair & (w.group.eq(r["group"]).to_numpy() if r["group"] != "All" else True)
                assert N(sel.sum()) == r["n_paired"]
    if typ == "gait":
        people = w.pid.to_numpy()
        homes = v.cluster.to_numpy()[i]
        p0, prm, p1 = guarded_difference(oldpair, base & paired, people, homes)
        _, _, n_base = guarded_difference(oldbase, base, people, homes)
        oldseen = oldpair | (oldbase & (death | (live & safe[j.clip(min=0)])))
        newseen = (base & paired) | (base & (death | safety))
        _, _, n_observed = guarded_difference(oldseen, newseen, people, homes)
    selected = w.loc[base]
    group, core, prob = matrix(c, v, selected, y[i[base]], typ)
    pair = paired[base]
    fixed = (death | safety)[base]
    observed = pair | fixed
    change = (end[base][pair] - y[i[base]][pair]) / dt[base][pair]
    assert np.isfinite(change).all()
    pid = selected.pid.to_numpy()
    cluster = v.cluster.to_numpy()[i[base]]
    assert all(
        min(np.unique(pid[pair & (group == k)]).size, np.unique(cluster[pair & (group == k)]).size)
        >= 10
        for k in range(4)
    )
    sensitive = [pair, ~pair, observed, ~observed, fixed]
    ok = all(min(np.unique(pid[m]).size, np.unique(cluster[m]).size) >= 10 for m in sensitive)
    qc = dict(
        n_baseline=N(len(selected)) if ok else "<10",
        n_slope_pairs=N(pair.sum()) if ok else "<10",
        n_composite_observed=N(observed.sum()) if ok else "<10",
        median_gap_years=float(np.median(dt[base][pair])),
        eligible_wave_pairs=[f"W{int(k)}-W{int(k) + h // 2}" for k in np.unique(selected.w1)],
        point_p75=float(np.quantile(-change, 0.75)),
    )
    if typ == "gait":
        qc.update(
            n_baseline=n_base if ok else "<10",
            n_slope_pairs=p1 if ok else "<10",
            n_composite_observed=n_observed if ok else "<10",
            gait_cleaning=dict(
                **obs["_gait_qc"], n_pairs_before=p0, n_pairs_removed=prm, n_pairs_after=p1
            ),
        )
        assert np.all((y[i[base]] >= GAIT_MIN) & (y[i[base]] <= GAIT_MAX))
        assert np.all((end[base][pair] >= GAIT_MIN) & (end[base][pair] <= GAIT_MAX))
    return cluster, group, core, prob, pair, observed, fixed, change, qc


def refit(c, n, risk, draws=B, with_composite=True):
    cluster, g, x, q, pair, obs, fixed, slope, qc = risk
    masks = [pair, obs] if with_composite else [pair]
    yobs = [m.astype(float) for m in masks]
    ref = [None] * 4
    ret = np.full((draws + 1, len(masks), 2, 4), np.nan)
    stats = np.zeros((draws + 1, len(masks), 2))
    thresh = np.zeros(draws + 1)
    ix = np.argsort(-slope)
    max_grad = 0.0
    xo = [x[m] for m in masks]
    for i in range(draws + 1):
        w = weights(seed(c), i - 1, n)[cluster] if i else np.ones(len(x))
        totals = np.bincount(g, weights=w, minlength=4)
        thresh[i] = wq(-slope, w[pair], 0.75, ix)
        if not i:
            assert abs(thresh[i] - qc["point_p75"]) < 1e-9
        binary = fixed.astype(float)
        binary[pair] = -slope >= thresh[i]
        for j, m in enumerate(masks):
            wm = w[m]
            bc = np.bincount(g[m], weights=wm, minlength=4)
            assert np.min(bc) > 0.0
            coef, pr, err = logfit(q, yobs[j], w, ref[j])
            if not i:
                ref[j] = coef
            max_grad = max(max_grad, err)
            stable = (bc / totals)[g[m]] / pr[m]
            lo, hi = wq(stable, wm, [0.01, 0.99])
            trimmed = np.clip(stable, lo, hi)
            stats[i, j] = [(wm @ trimmed) ** 2 / (wm @ (trimmed * trimmed)), trimmed[wm > 0].max()]
            for l, weight in enumerate([wm, wm * trimmed]):
                if j == 0:
                    coef = reg_slope(xo[j], slope, weight)
                else:
                    coef, _, err = logfit(xo[j], binary[obs], weight, ref[2 + l])
                    if not i:
                        ref[2 + l] = coef
                    max_grad = max(max_grad, err)
                ret[i, j, l] = standardized(x, w, coef, j == 1)
        if (i + 1) % 100 == 0:
            print("objective", c, i + 1, flush=True)
    assert np.isfinite(ret).all()
    if with_composite:
        assert np.max(ret[:, 1]) <= 1 and np.min(ret[:, 1]) >= 0
    else:
        qc.pop("n_composite_observed")
    qc.update(max_logistic_gradient=max_grad, success=draws, requested=draws, rate=1.0)
    return ret, stats, thresh, qc


def run(c):
    assert c in PLAN
    v, I, Y, death, o = prepare(c)
    meas = measured(c, v)
    n = int(v.cluster.max() + 1)
    draw = {}
    qa = []
    for typ, h in PLAN[c]:
        for cap in [6, 9] if c == "elsa" else [None]:
            key = typ + str(h) + ("_W" + str(cap) if cap else "")
            print("Objective", c, key, "start", flush=True)
            w, _, _ = make(c, v, death, o, h // 2 + 2, cap)
            risk = make_risk(c, v, w, typ, h, meas)
            base = dict(cohort=c, measure=typ, years=h, ELSA_end=cap, archive_key=key)
            if risk is None:
                qa.append(
                    dict(
                        **base,
                        status="unavailable",
                        reason="CHARLS W4 and W5 have no grip measurement, so no aligned four-wave retest is possible.",
                    )
                )
                continue
            r, s, t, checks = refit(c, n, risk, B, cap != 9)
            draw[key + "__means"] = r
            draw[key + "__weights_qa"] = s
            draw[key + "__decline_p75"] = t
            qa.append(dict(**base, status="ok", **checks))
            print("Objective", c, key, "complete", flush=True)
    np.savez_compressed(DRAWS / f"physical_{c}.npz", **draw)
    dump(WORK / f"physical_{c}.json", qa)
    return True


def worker(c):
    try:
        return run(c)
    except BaseException as e:
        error(e)
        return False


def collect():
    rows = []
    qc = []
    cache = {}
    for c in PLAN:
        checks = load(WORK / f"physical_{c}.json")
        qc.extend(checks)
        with np.load(DRAWS / f"physical_{c}.npz", allow_pickle=False) as data:
            for r in checks:
                if r["status"] != "ok":
                    continue
                key = r["archive_key"]
                num = 1 if r["ELSA_end"] == 9 else 2
                x = data[key + "__means"]
                stats = data[key + "__weights_qa"]
                threshold = data[key + "__decline_p75"]
                assert (
                    x.shape == (B + 1, num, 2, 4)
                    and stats.shape == (B + 1, num, 2)
                    and threshold.shape == (B + 1,)
                )
                assert (
                    np.isfinite(x).all()
                    and np.isfinite(stats).all()
                    and np.isfinite(threshold).all()
                )
                assert np.min(stats) > 0.0 and abs(threshold[0] - r["point_p75"]) < 1.0e-10
                cache[c, r["measure"], r["years"], r["ELSA_end"]] = x, stats, r
    for typ, h in [("grip", 2), ("grip", 4), ("gait", 2), ("gait", 4)]:
        sequence = [c for c in PLAN if (typ, h) in PLAN[c]]
        for outcome_id, target in enumerate(TARGETS):
            scopes = ["primary"]
            if "elsa" in sequence and outcome_id == 0:
                scopes += ["ELSA_W1_6" if h == 2 else "ELSA_W1_9"]
            for scope in scopes:
                cap = {"ELSA_W1_6": 6, "ELSA_W1_9": 9}.get(scope, 6 if h == 4 or outcome_id else 9)
                for j, model in enumerate(MODELS):
                    for a, b in COMPARISONS:
                        unit = (
                            "risk difference"
                            if outcome_id
                            else ("kg/year" if typ == "grip" else "(m/s)/year")
                        )
                        tags = dict(
                            years=h,
                            measure=typ,
                            scope=scope,
                            outcome=target,
                            model=model,
                            contrast=GROUPS[a] + "-" + GROUPS[b],
                            unit=unit,
                        )
                        paired = {}
                        for c in sequence:
                            end = cap if c == "elsa" else None
                            if (c, typ, h, end) not in cache:
                                assert c == "charls" and h == 4
                                if scope == "primary":
                                    note = next(
                                        r["reason"] for r in qc if r["status"] == "unavailable"
                                    )
                                    rows.append(
                                        dict(
                                            cohort=c,
                                            **tags,
                                            status="unavailable",
                                            included="",
                                            reason=note,
                                        )
                                    )
                                continue
                            x, s, q = cache[c, typ, h, end]
                            y = x[:, outcome_id, j, :]
                            diff = y[:, a] - y[:, b]
                            paired[c] = diff
                            if scope != "primary" and c != "elsa":
                                continue
                            est = infer(diff)
                            assert est["valid"] == B
                            n = q["n_slope_pairs"] if not outcome_id else q["n_composite_observed"]
                            rows.append(
                                dict(
                                    cohort=c,
                                    **tags,
                                    status="ok",
                                    included=c,
                                    **est,
                                    ELSA_end=end,
                                    n_baseline=q["n_baseline"],
                                    n_analyzed=n,
                                    median_gap_years=q["median_gap_years"],
                                    p75_annual_decline=q["point_p75"] if outcome_id else None,
                                    standardized_first=y[0, a],
                                    standardized_second=y[0, b],
                                    ess=s[0, outcome_id, 0] if j else None,
                                    max_weight=s[0, outcome_id, 1] if j else None,
                                )
                            )
                        if len(paired) > 1:
                            pool = infer(np.stack(list(paired.values())))
                            assert (
                                pool["k"] == len(paired)
                                and pool["valid"] == B
                                and pool["hk_scale"] >= 1
                            )
                            reason = (
                                "CHARLS four-year grip is structurally unavailable."
                                if typ == "grip" and h == 4
                                else ""
                            )
                            rows.append(
                                dict(
                                    cohort="pooled",
                                    **tags,
                                    status="ok",
                                    included="|".join(paired),
                                    ELSA_end=cap if "elsa" in paired else None,
                                    reason=reason,
                                    **pool,
                                )
                            )
    assert (
        not pd.DataFrame(rows)
        .duplicated(["cohort", "years", "measure", "scope", "model", "outcome", "contrast"])
        .any()
    )
    dest = OUT / "tables" / CSV
    pd.DataFrame(rows).to_csv(dest, index=False, encoding="utf-8-sig")
    gait_qc = {}
    for result in qc:
        if result["measure"] != "gait":
            continue
        rec = result.pop("gait_cleaning")
        c = result["cohort"]
        pair = {k: rec.pop(k) for k in ["n_pairs_before", "n_pairs_removed", "n_pairs_after"]}
        if c not in gait_qc:
            gait_qc[c] = {**rec, "pairs": []}
        assert all(gait_qc[c][k] == v for k, v in rec.items())
        gait_qc[c]["pairs"].append(dict(years=result["years"], ELSA_end=result["ELSA_end"], **pair))
    assert set(gait_qc) == set(DIST)
    manifest = dict(
        checks=qc,
        tables_rows=len(rows),
        requested=B,
        gait_qc=gait_qc,
        gait_audit="Counts before age and landmark filtering cover all original person-wave measurements with finite positive mean seconds. Converted values below 0.05 or above 3.00 m/s were set to missing at each visit before selecting baseline and follow-up pairs. Pair changes use eligible windows and the original cohort-specific age criteria. If either the removed or retained subset has fewer than 10 distinct people or fewer than 10 households, its count and the complementary count are both shown as <10. This also covers repeated tests in the full visit series. A masked post-cleaning count cannot be interpreted as a small sample.",
        successes=sum(q["success"] for q in qc if q["status"] == "ok"),
        max_gradient=max(q["max_logistic_gradient"] for q in qc if q["status"] == "ok"),
        archive="One numeric NPZ per cohort. Keys combine measure, horizon, ELSA end wave if applicable and array type. Row 0 holds the point estimate, followed by paired household resamples. Means axes are draw, outcome, model, symptom group. Weights QA axes are draw, outcome, ESS and maximum clipped stabilized weight. Each P75 is re-estimated within draw. W1–9 includes slope only.",
        groups=GROUPS,
        models=MODELS,
        outcomes=TARGETS,
        sample="Disjoint windows. Baseline must have a valid test and both intended waves must support it. Two-year measurements require the adjacent visit. Four-year measurements require the next two successive visits and a total interview interval of 3 to below 5 years. Confirmed deaths by scheduled wave are retained in the composite. A missing follow-up test is not interpreted as a negative event.",
        measurement="Peak measured grip of either hand in kg, valid range (0,100], using the largest valid trial if needed. ELSA W8/9 aligned to actual nurse wave. Gait speed uses walking distance divided by average valid seconds. HRS 98.5 inches at ages 65+, ELSA 8 feet at 60+, CHARLS 2.5 m at 60+. Annual change uses the interview interval, including for nurse tests. Speeds outside the inclusive range [0.05, 3.00] m/s are excluded at each visit before pair selection.",
        references="Harmonized HRS D p655 and HRS 2008/2010 Physical Measures p18 specify the HRS course length. Harmonized ELSA G3 pp868,905,910, ELSA nurse guide p12, Harmonized CHARLS pp576,603, Harmonized SHARE F pp700,707. No documented equipment switch was identified in the analyzed grip or gait pairs. No device serial numbers were used.",
        modeling="Least squares for annual slope. Standardized logistic differences for annual decline >= within-cohort, measure, horizon and follow-up scope P75 or explicit health/safety noncompletion (SFT) or confirmed death. Attempt failure alone has no inferred cause. Separate retest and composite ascertainment models. Logistic ridge 0.5 on the summed negative log likelihood, intercept excluded. Stabilization by symptom group response, truncation at frequency-weighted 1st and 99th percentiles. All stages refit within resamples.",
        adjustment="Group, baseline test, f at t0 and t1, age, sex, education, disease count categories and types, cognition at t0 and t1. Missing indicators retained. Retest models additionally include wave, age squared, baseline test squared. Each group is standardized over the same eligible baseline distribution within the draw.",
        scope="ELSA W1–9 primary two-year slope, W1–6 primary four-year slope. The alternate ELSA window is also reported for slopes. All ELSA composite endpoints use W1–6. HRS four-year gait has no pooled counterpart. CHARLS four-year grip cannot be estimated because neither W4 nor W5 has the test.",
    )
    dump(WORK / "obj_qa.json", manifest)
    return serial(manifest)


def main():
    with ProcessPoolExecutor(max_workers=3) as pool:
        if not all(pool.map(worker, ["share", "hrs", "elsa", "charls"])):
            raise ArithmeticError("objective")
    return collect()
