"""Death retention, KLoSA replication, measured strength + repeat-assessment weights.
Only coefficient arrays and aggregated statistics leave memory.
"""

from src.config import SEED, BOOTSTRAP_REPS, manifest


import numpy as np
import pandas as pd
from src.harmonization.runtime_utils import N, OUT, base, death_end, describe, rate, seed, serial
from src.stochastic_dynamics.ode_model import weights
from src.stochastic_dynamics.ode_objective import (
    DIS,
    PAIRS,
    bootstrap_mle,
    check_gradient,
    grip_panel,
    korean_panel,
    masks,
    proportion,
    quality,
)
from src.stochastic_dynamics.meta_synthesis import compare, derive, record
from src.harmonization.vital_mortality import _get, _key
from src.harmonization.multimorbidity_design import _norm
from src.harmonization.exposures import _groups
from src.stochastic_dynamics.meta_synthesis import summary
from src.harmonization.cohort_setup import assignment, setup
from scipy.special import expit
import pyarrow.parquet as pq
import re

B = BOOTSTRAP_REPS
PEER = [
    ("PP_2+", "G1_hist"),
    ("PC_2+", "G1_hist"),
    ("PP_2+", "PC_2+"),
    ("G3_2+", "G1_hist"),
    ("G1_hist", "S0_clean"),
    ("PP_2+", "S0_clean"),
]


def strata(d, edu=False):
    out = masks(d, edu)
    out["G1_hist"] = d.state.eq("G1")
    for g in ["S0_clean", "PP_2+", "PC_2+", "G3_2+"]:
        out[g] = d.state.eq(g)
    return out


def risk(c, payload):
    if c == "klosa":
        v, d, q = payload
        source = q["early_source"]
        eligible = q["early_eligible"]
        note = q["death"]
        assert q["early_pass"]
    else:
        v, I, Y, death, o = payload
        d = o.frame()
        # Independent audit uses unbounded death intervals before application
        # of scheduled visit criteria; eligibility is otherwise identical.
        dt, ex, _ = death_end(c, v, int(v.wave.max()), relax=True)
        ok = v.age.ge(50).to_numpy() & o.valid
        if c == "elsa":
            ok &= v.entry.le(89).to_numpy()
        short = (dt > 0) & (dt < 0.5)
        source = N(short.sum())
        eligible = N((short & ok).sum())
        obs = d.dead & d.dt.lt(0.5)
        assert np.array_equal(v.index.isin(d.index[obs]), ok & short)
        note = death[2]["note"]
    early = d.dead & d.dt.lt(0.5)
    assert d.loc[early, "surv"].all() and d.loc[early, "dt"].gt(0).all()
    old = d if c in ["hrs", "elsa"] else d.loc[~early]
    return dict(
        **describe(d),
        old_classified=N(old.group.ge(0).sum()) if c == "klosa" else None,
        old_intervals=N(len(old)),
        old_deaths=N(old.dead.sum()),
        early_source=source,
        early_eligible=eligible,
        early_kept=N(early.sum()),
        early_exact=N((early & d.exact).sum()),
        early_interval=N((early & ~d.exact).sum()),
        early_recovered=N(len(d) - len(old)),
        early_kept_all=True,
        early_surv_included=True,
        survival_intervals=N(d.surv.sum()),
        survival_deaths=N((d.surv & d.dead).sum()),
        followup_note=note,
    )


def parsed_mmse(v):
    """Independent whitelist check in original survey files and their five repeated datasets."""
    cat = manifest()
    names = pq.ParquetFile(cat["F12669"]).schema_arrow.names
    w5 = [n for n in names if n.lower().startswith("r5")]
    match = [
        k
        for k in names
        if re.search(
            "mmse|cog|recall|imrc|dlrc|orient|memo|serial7|verbfl|vocab|counti|drawp|calc", k, re.I
        )
    ]
    assert not match
    audit = dict(
        source="F12669",
        fields_scanned=len(names),
        respondent_w5_fields=w5,
        candidate_matches=match,
        reconstruction_in_F12669=False,
        additional_files={},
        validation="Rebuild total score from C401 to C419 after verifying all five imputations agree. Recode 5 to 0 and C417 values of 1 or 3 to 1. Require complete scores between 0 and 30.",
    )
    core = v.cog_total.copy()
    w5core = core.copy()
    w5native = core.copy()
    full = core.copy()
    for w, files in [
        (3, ["F12687"]),
        (4, ["F12699"]),
        (5, ["F12710", "F12712"]),
        (6, ["F12727"]),
        (7, ["F12739"]),
    ]:
        q = v.loc[v.wave.eq(w), ["person", "cog_total"]].copy()
        key = _key(q.person, "klosa")
        parts = []
        flds = [f"w0{w}c{x}" for x in range(401, 420)]
        task = f"w0{w}c417"
        mm = f"w0{w}mmse"
        imp = "vimputation_" if w < 6 else "v_imputation_"
        for file in files:
            a = _get(cat[file], ["pid", imp, *flds, mm])
            a["key"] = _key(a.pid, "klosa")
            a = a.loc[a.key.isin(key) & a[imp].isin([1, 2, 3, 4, 5])].copy()
            assert a[imp].nunique() == 5 and not a.duplicated(["key", imp]).any()
            assert a.groupby("key").size().eq(5).all()
            assert a.groupby("key")[flds + [mm]].nunique(dropna=False).le(1).all().all()
            a = a.drop_duplicates("key").set_index("key")
            r = a[flds].astype(float).replace(5.0, 0.0)
            r[task] = a[task].isin([1, 3]).astype(float).where(a[task].notna())
            scores = r.sum(axis=1, min_count=len(flds))
            assert np.allclose(scores.to_numpy(float), a[mm].to_numpy(float), equal_nan=True)
            assert scores.dropna().between(0, 30).all()
            core_version = scores - a[task].eq(1).astype(float)
            common = q.cog_total.copy()
            common.index = key
            common = common.reindex(a.index)
            checked = common.notna()
            assert (core_version[checked] == common[checked]).all()
            audit["additional_files"][file] = dict(
                wave=w,
                items=flds,
                score=mm,
                replicas=5,
                replicas_identical=True,
                register_agreement=True,
                matched_people=N(len(a)),
                valid_scores=N(scores.notna().sum()),
                common_people=N(checked.sum()),
                one_point_difference=N((checked & (scores != common)).sum()),
            )
            parts.append(pd.DataFrame({"sum": scores, "aligned": core_version}))
        panel = pd.concat(parts)
        assert panel.index.is_unique and key.isin(panel.index).all()
        aligned = panel.reindex(key)
        full.loc[q.index] = aligned["sum"].to_numpy()
        if w == 5:
            w5core.loc[q.index] = aligned["aligned"].to_numpy()
            w5native.loc[q.index] = aligned["sum"].to_numpy()
            audit.update(
                w5_before=proportion(q.cog_total.notna()),
                w5_after=proportion(aligned["sum"].notna()),
                w5_added=N(aligned["sum"].notna().sum() - q.cog_total.notna().sum()),
            )
    audit["sensitivity"] = (
        "Wave 5 completion uses the aligned or native C417 rule. Native analysis uses recomputed totals in waves 3 to 7. Each variant has separate educational norms. Wave 8 is an endpoint."
    )
    return dict(function_w5=w5core, function_w5_native=w5native, function_native=full), audit


def replace_cognition(v, d, values):
    at = v.index.isin(d.index)
    cog, _, ref = _norm(values.to_numpy(float), v.age.to_numpy(), v.edu.to_numpy(), v, at, False)
    cog[values.le(9).to_numpy()] = 1
    mood = v.cesd10a.where(v.wave.isin([3, 4]), v.cesd10b)
    psy = np.where(mood.notna(), mood.ge(10).astype(float), np.nan)
    q = v.copy()
    q.group = _groups(q[DIS].to_numpy(float), psy, cog)
    q.state = assignment(
        q[DIS].mask(q[DIS].eq(1).groupby(q.pid).cummax(), 1.0).to_numpy(float), psy, cog
    )
    r = d.copy()
    r.group = q.loc[r.index, "group"]
    r.state = q.loc[r.index, "state"]
    return q, r, dict(ref=ref, classified=describe(r[r.group.ge(0)]))


def derive_korea(a):
    y = derive(a)
    out = {k: y[k] for k in ["delta_f", "delta_t", "t20", "D70", "R70", "h70", "f70"]}
    out["v70"] = 0.8 * y["D70"] - 0.2 * y["R70"]
    f = y["f70"]
    D = np.exp(y["d0"] + y["df"] * f + y["dt"] * 70.0)
    R = np.exp(y["r0"] + y["rf"] * f + y["rt"] * 70.0)
    k = (D + R) * (1.0 - y["delta_f"] * f * (1.0 - f))
    out["kappa70"] = np.where(k > 0, k, np.nan)
    out["tau70"] = 1.0 / out["kappa70"]
    ci = summary(y["delta_t"])["ci95"]
    unstable = ci is None or ci[0] < 0.005 or y["delta_f"][0] >= 6.25
    if unstable:
        out.pop("t20")
    return out, bool(unstable)


def korea_function(d, nfam, sd, raw, tag):
    models = {}
    qc = {}
    for label, mask in strata(d, True).items():
        key = tag + "_" + label
        if label.startswith("edu") and tag != "function":
            key = "function_" + label
        if key in raw:
            arr = raw[key]
            qc[label] = dict(status="reused", source=key)
        else:
            arr, qc[label] = bootstrap_mle(d.loc[mask], B, nfam, sd, True)
        if np.isfinite(arr[0, 0]):
            raw[key] = arr
            models[label], unstable = derive_korea(arr)
            qc[label]["unstable_ratio"] = unstable
            qc[label]["t20_status"] = "Unstable / Not estimable" if unstable else "stable"
    return dict(**record(models, compare(models, PAIRS + PEER)), qc=qc)


def binary_grip(d, p20, nfam, sd, raw):
    out = {}
    for name, thresholds in [("grip", [16.0, 27.0]), ("grip_p20", p20)]:
        models = {}
        qc = {}
        t = np.where(d.sex.eq(1), thresholds[1], thresholds[0])
        start = d.kg.lt(t)
        end = d.end_kg.lt(t)
        d = d.assign(transition=start.ne(end))
        for label, mask in masks(d).items():
            m = {}
            for event, riskset in [("D70", ~start), ("R70", start)]:
                a, qc[label + "_" + event] = bootstrap_mle(d.loc[mask & riskset], B, nfam, sd)
                if np.isfinite(a[0, 0]):
                    raw[name + "_" + label + "_" + event] = a
                    m[event] = np.exp(a[:, 0]) * np.cosh(0.5 * a[:, 2])
            models[label] = m
        out[name] = dict(
            **record(models, compare(models, PAIRS)),
            qc=qc,
            threshold_kg=dict(female=thresholds[0], male=thresholds[1]),
        )
    return out


def gap_pairs(x, at, lag):
    # Follow planned waves, not "observed pair number". Intermediate interview
    # completion is not required. Re-use eligible baselines across scenarios.
    key = pd.MultiIndex.from_arrays([x.pid, x.wave])
    query = pd.MultiIndex.from_arrays([x.pid, x.wave + lag])
    j = key.get_indexer(query)
    dt = np.round((x.date.to_numpy()[j] - x.date.to_numpy()) * 12) / 12.0
    allowed = ((dt >= 3) & (dt <= 5)) if lag == 2 else ((dt >= 1) & (dt < 3))
    kg = x.kg.to_numpy()[j]
    keep = at & (j >= 0) & np.isfinite(kg) & allowed
    t = x.loc[keep].copy()
    t["dt"] = dt[keep]
    t["end_kg"] = kg[keep]
    t["change"] = (t.end_kg - t.kg) / t.dt
    return t


class Repeat:
    """Logistic model for the composite of being alive AND measured again.
    Shared household bootstrap re-estimates selection and capped weights.
    """

    def __init__(self, c, x, at, pair):
        waves = {
            "hrs": [7, 8, 9, 10, 11, 12],
            "elsa": [2, 4, 6],
            "share": [1, 2, 4, 5, 6, 7],
            "charls": [1, 2],
            "klosa": [3, 4, 5, 6, 7],
        }[c]
        risk = x.loc[at & x.wave.isin(waves) & x.date.notna() & x.edu.notna()].copy()
        self.ix = risk.index.get_indexer(pair.index)
        self.family = risk.cluster.to_numpy(int)
        self.n = len(risk)
        self.y = risk.index.isin(pair.index).astype(float)
        self.p = risk.pid.nunique()
        assert (self.ix >= 0).all() and self.y.sum() == len(pair)
        age = (risk.age.to_numpy() - 70) / 10
        kg = (risk.kg.to_numpy() - 30) / 10
        sex = risk.sex.to_numpy() - 0.5
        cov = dict(
            intercept=np.ones(self.n),
            age=age,
            age_sq=age**2,
            male=sex,
            grip=kg,
            grip_sq=kg**2,
            male_grip=sex * kg,
            function=risk.f.fillna(risk.f.mean()).to_numpy(),
            edu2=risk.edu.eq(2),
            edu3=risk.edu.eq(3),
        )
        if risk.loc[risk.f.isna(), "pid"].nunique() >= 10:
            cov["missing_function"] = risk.f.isna()
        for k in [-1, 1, 2, 3, 4, 5, 6, 7]:
            flag = risk.group.eq(k)
            if risk.loc[flag, "pid"].nunique() >= 10:
                cov["class_" + str(k)] = flag
        for w in waves[1:]:
            cov["wave_" + str(w)] = risk.wave.eq(w)
        self.X = np.ascontiguousarray(np.column_stack(list(cov.values())).astype(float))
        self.names = list(cov)
        assert np.isfinite(self.X).all()
        self.ridge = np.r_[0.0, np.full(len(cov) - 1, 0.01)] / self.n
        self.base = np.zeros(len(cov))
        self.base[0] = np.log(self.y.mean() / (1 - self.y.mean()))
        self.w = np.ones(self.n)
        self.aux = dict(
            people=N(self.p),
            intervals=N(self.n),
            repeat_visits=N(self.y.sum()),
            repeated_fraction=rate(self.y.sum(), self.n),
            origin_waves=waves,
            covariates=self.names,
        )

    def obj(self, b):
        e = self.X @ b
        L = (np.logaddexp(0, e) - self.y * e) @ self.w / self.n + 0.5 * self.ridge @ np.square(b)
        g = (self.w * (expit(e) - self.y)) @ self.X / self.n + self.ridge * b
        return L, g

    def fit(self, w):
        self.w = w[self.family]
        b = self.base.copy()
        for it in range(25):
            p = expit(self.X @ b)
            g = (self.w * (p - self.y)) @ self.X / self.n + self.ridge * b
            gn = float(max(abs(g)))
            if gn < 1.0e-8:
                break
            H = (self.X.T * (self.w * p * (1.0 - p))) @ self.X / self.n + np.diag(self.ridge)
            step = np.linalg.solve(H, g)
            b -= step / max(1.0, max(abs(step)) / 4)
        if gn >= 1.0e-8:
            raise ArithmeticError()
        if not hasattr(self, "error"):
            self.error = check_gradient(self.obj, b)
            self.base = b.copy()
        P = p[self.ix]
        stabilizer = self.w @ self.y / self.w.sum()
        untrim = stabilizer / P
        sw = self.w[self.ix]
        q = np.quantile(np.repeat(untrim, sw.astype(int)), [0.01, 0.99])
        v = np.clip(untrim, *q)
        if "ess" not in self.aux:
            self.aux.update(
                probability_quantiles=np.quantile(p, [0.01, 0.5, 0.99]),
                clip=q,
                ess=v.sum() ** 2 / (v @ v),
                max_weight=v.max(),
                retest_design="observed survival and valid reassessment",
                ridge=0.01,
            )
        return b, gn, v


class Slope:
    """WLS with cohort-common baseline standard. Bootstrap refits WLS each time."""

    def __init__(self, x, y, ix, B):
        self.x = np.ascontiguousarray(x[ix])
        self.y = y[ix]
        self.ix = ix
        self.arr = np.full((B + 1, x.shape[1]), np.nan)
        self.norms = []

    def fit(self, k, w):
        x = self.x
        y = self.y
        h = w[self.ix]
        norm = h.sum()
        if norm <= 0:
            return
        Q = (x.T * h) @ x / norm
        L = x.T @ (h * y) / norm
        if np.linalg.matrix_rank(Q) < len(L):
            return
        b = np.linalg.solve(Q, L)
        gn = float(max(abs(Q @ b - L)))
        if gn >= 1.0e-8:
            return
        if not k:

            def likelihood(bb):
                e = x @ bb - y
                return 0.5 * ((h * e) @ e) / norm, x.T @ (h * e) / norm

            self.error = check_gradient(likelihood, b)
        self.arr[k] = b
        self.norms.append(gn)


def slopes(c, pair, standard, nfam, sd, raw, tag, selection=None):
    d = pair.loc[pair.edu.notna()].copy()
    X = np.column_stack(
        [
            np.ones(len(d)),
            (d.age - 70) / 10,
            d.sex - 0.5,
            (d.kg - standard["mean_kg"]) / 10,
            d.edu.eq(2).astype(float) - standard["edu2"],
            d.edu.eq(3).astype(float) - standard["edu3"],
        ]
    )
    Xcategorical = X
    X = np.column_stack([Xcategorical[:, :4], Xcategorical[:, 4] + 2 * Xcategorical[:, 5]])
    y = d.change.to_numpy()
    fam = d.cluster.to_numpy(int)
    labels = [tag] if selection is None else [tag, "ipw"]
    fit = {}
    qc = {}
    for label in labels:
        fit[label] = {}
        qc[label] = {}
        for g, mask in strata(d).items():
            p = d.loc[mask]
            qc[label][g] = dict(intervals=N(len(p)), people=N(p.pid.nunique()))
            if p.pid.nunique() < 10:
                qc[label][g]["status"] = "insufficient"
                continue
            fit[label][g] = Slope(X, y, np.flatnonzero(mask.to_numpy()), B)
    if selection:
        ps_beta = np.full((B + 1, selection.X.shape[1]), np.nan)
        norms = []
    for k in range(B + 1):
        w = weights(sd, k - 1, nfam) if k else np.ones(nfam)
        own = w[fam]
        if selection:
            ps_beta[k], gn, v = selection.fit(w)
            norms.append(gn)
        for label in labels:
            a = own * v if label == "ipw" else own
            for g, model in fit[label].items():
                model.fit(k, a)
                if not k:
                    xm = Xcategorical[model.ix]
                    wls = xm.T * a[model.ix]
                    Q = wls @ xm
                    if np.linalg.matrix_rank(Q) == Q.shape[0]:
                        r = wls @ y[model.ix]
                        coeff = np.linalg.solve(Q, r)
                        err = max(abs(Q @ coeff - r)) / len(model.y)
                        assert err < 1.0e-8

                        def alt(bb):
                            resid = xm @ bb - model.y
                            wt = a[model.ix]
                            return 0.5 * ((wt * resid) @ resid) / len(model.y), xm.T @ (
                                wt * resid
                            ) / len(model.y)

                        qc[label][g]["categorical_check"] = dict(
                            identifiable=True,
                            estimate=coeff[0],
                            gradient_max=err,
                            gradient_error=check_gradient(alt, coeff),
                        )
                    else:
                        qc[label][g]["categorical_check"] = dict(identifiable=False)
    if selection:
        raw["selection_beta"] = ps_beta
        qc["ipw"]["selection"] = quality(selection.aux, norms, selection.error, B)
    result = {}
    for label in labels:
        models = {}
        for key, o in fit[label].items():
            if not np.isfinite(o.arr[0, 0]):
                qc[label][key]["status"] = "rank_deficient"
                continue
            raw[label + "_" + key + "_slope"] = o.arr
            qc[label][key] = quality(qc[label][key], o.norms, o.error, B)
            models[key] = dict(slope=o.arr[:, 0])
        ans = record(models, compare(models, PAIRS + PEER))
        ans.update(
            qc=qc[label],
            slope_reference=standard,
            people=N(d.pid.nunique()),
            intervals=N(len(d)),
            median_dt=d.dt.median(),
            iqr_dt=d.dt.quantile([0.25, 0.75]).tolist(),
        )
        result[label] = ans
    return result


def run(c):
    raw = {}
    if c == "klosa":
        payload = korean_panel()
        v, r, ka = payload
        sd = SEED + 6
    else:
        sd = seed(c)
        if c != "mhas":
            panel, v, I, Y, t, o = setup(c)
            payload = v, I, Y, t, o
            ref = panel.attrs["info"]["ref"]
        else:
            payload = base(c)
    death = risk(c, payload)
    if c == "mhas":
        return dict(death=death)
    nfam = int(v.cluster.max()) + 1
    d, audit, p20, x, at = grip_panel(c, v)
    audit.update(
        bootstrap=B,
        seed=sd,
        grouping="Current classification for single-domain groups, cumulative disease histories for burden-defined phenotypes.",
        IPW="Logistic model for survival with retesting at eligible starts. Refit by household bootstrap and trim stabilized weights at percentiles 1 and 99.",
        gaps="Adjacent measured visits 2.5 to 5.5 years apart in HRS and 0.5 to 4.5 elsewhere. Two-year check at +1 wave in [1,3), four-year at +2 waves in [3,5].",
        slope="Annualized change adjusted for initial strength, age, sex and ordinal education. Standardize to age 70, equal sexes, cohort mean strength and educational composition.",
        columns_slope=["slope", "age_per10", "male", "grip_per10", "education_ordinal"],
        columns_function="d0 df dt r0 rf rt h0 hf ht".split(),
        columns_binary=["intercept", "age_per10", "male"],
        archive="First row gives the point estimate, followed by paired household refits. Missing values use NaN.",
    )
    s = d.loc[d.edu.notna() & d.group.ge(0)]
    standard = dict(
        mean_kg=float(s.kg.mean()), edu2=float(s.edu.eq(2).mean()), edu3=float(s.edu.eq(3).mean())
    )
    selection = Repeat(c, x, at, d.loc[d.edu.notna()])
    out = slopes(c, d, standard, nfam, sd, raw, "grip", selection)
    out.update(slopes(c, gap_pairs(x, at, 2), standard, nfam, sd, raw, "gap4"))
    if c in ["share", "charls", "klosa"]:
        out.update(slopes(c, gap_pairs(x, at, 1), standard, nfam, sd, raw, "gap2"))
        diffs = {}
        for g, h in PAIRS + PEER:
            keys = [f"{label}_{a}_slope" for label in ["gap4", "gap2"] for a in [g, h]]
            if all(k in raw for k in keys):
                u, vv, o, p = (raw[k][:, 0] for k in keys)
                diffs[g + "_" + h] = dict(slope=summary((u - vv) - (o - p)))
        out["gap4_minus_2"] = dict(contrasts=diffs)
    if c == "klosa":
        audit["korea"] = ka
        out["function"] = korea_function(r, nfam, sd, raw, "function")
        other = binary_grip(d, p20, nfam, sd, raw)
        for role in ["models", "contrasts"]:
            for g, stats in other["grip"][role].items():
                out["grip"][role].setdefault(g, {}).update(stats)
        out["grip"]["qc"].update(other["grip"]["qc"])
        out["grip"]["threshold_kg"] = other["grip"]["threshold_kg"]
        out["grip_p20"] = other["grip_p20"]
        cases, audit["cognitive_rebuild"] = parsed_mmse(v)
        for tag, val in cases.items():
            q, t, note = replace_cognition(v, r, val)
            out[tag] = korea_function(t, nfam, sd, raw, tag)
            audit[tag] = note
            if tag == "function_native":
                u = d.copy()
                u.group = q.loc[u.index, "group"]
                u.state = q.loc[u.index, "state"]
                out.update(slopes(c, u, standard, nfam, sd, raw, "grip_native"))
    else:
        audit["reference_norms"] = ref
    out.update(audit=audit, death=death)
    target = OUT / "draws"
    target.mkdir(exist_ok=True)
    np.savez_compressed(target / f"{c}_strength.npz", **raw)
    return serial(out)


def tables(results, meta):
    """Release aggregate statistics, no participant rows or identifiers."""
    import csv

    folder = OUT / "tables"
    folder.mkdir(exist_ok=True)
    counts = {}

    def write(name, rows):
        p = folder / (name + ".csv")
        cols = dict.fromkeys(k for row in rows for k in row)
        with p.open("w", encoding="utf-8-sig", newline="") as f:
            dest = csv.DictWriter(f, fieldnames=cols)
            dest.writeheader()
            for row in rows:
                dest.writerow(row)
        counts[p.name] = len(rows)

    def label(c):
        return c.upper() if c != "klosa" else "KLoSA"

    def interval(s, key="ci95"):
        u = s.get(key)
        return u if isinstance(u, (list, tuple, np.ndarray)) and len(u) == 2 else (None, None)

    def stat(q):
        h = q.get("HKSJ") or {}
        d = q.get("DL") or {}
        pi = interval(q, "prediction")
        a, b = interval(q)
        aa, bb = interval(h)
        cc, dd = interval(d)
        return dict(
            estimate=q.get("estimate"),
            CI95_lo=a,
            CI95_hi=b,
            SE=q.get("se"),
            p=q.get("p"),
            valid=q.get("valid"),
            k=q.get("k"),
            tau2=q.get("tau2"),
            I2=q.get("I2"),
            PI95_lo=pi[0],
            PI95_hi=pi[1],
            HKSJ=h.get("estimate"),
            HKSJ_lo=aa,
            HKSJ_hi=bb,
            HKSJ_SE=h.get("se"),
            HKSJ_p=h.get("p"),
            DL=d.get("estimate"),
            DL_lo=cc,
            DL_hi=dd,
            DL_SE=d.get("se"),
            DL_p=d.get("p"),
        )

    write(
        "six_cohort_death_audit",
        [dict(cohort=label(c), **row["death"]) for c, row in results.items()],
    )
    grip = []
    korea = []
    quality = []
    selection = []
    unit = dict(
        t20="years",
        tau70="years",
        delta_f="feedback slope",
        delta_t="per year",
        f70="fraction",
        slope="kg/year",
        v70="FI/year",
    )

    def add(source, tag, s):
        for kind in ["models", "contrasts"]:
            for g, t in s.get(kind, {}).items():
                for k, v in t.items():
                    if not v or "estimate" not in v:
                        continue
                    row = dict(
                        cohort=source,
                        method=("REML modified HK" if source == "Meta" else "Household bootstrap"),
                        analysis=tag,
                        type=kind,
                        comparison=g,
                        metric=k,
                        unit=unit.get(k, "per year"),
                        **stat(v),
                    )
                    if v.get("k") == 2:
                        row["flag"] = "Exploratory k=2; no prediction interval"
                    if tag.startswith("function"):
                        if k == "t20":
                            row["flag"] = "stable components"
                        korea.append(row)
                    else:
                        grip.append(row)
                if tag.startswith("function") and "t20" not in t:
                    korea.append(
                        dict(
                            cohort=source,
                            method="Household bootstrap",
                            analysis=tag,
                            type=kind,
                            comparison=g,
                            metric="t20",
                            unit="years",
                            flag="Unstable / Not estimable",
                        )
                    )
        if source == "Meta":
            return
        for g, q in s.get("qc", {}).items():
            alt = q.get("categorical_check", {})
            row = dict(cohort=source, analysis=tag, comparison=g)
            for item in (
                "status",
                "people",
                "intervals",
                "events",
                "requested",
                "successful",
                "rate",
                "gradient_max",
                "bootstrap_gradient_max",
                "gradient_error",
                "t20_status",
                "source",
            ):
                row[item] = q.get(item)
            row.update(
                categorical_education_identified=alt.get("identifiable"),
                categorical_education_slope=alt.get("estimate"),
                categorical_gradient=alt.get("gradient_max"),
                categorical_error=alt.get("gradient_error"),
            )
            quality.append(row)

    for c, r in results.items():
        if "grip" not in r:
            continue
        q = r["ipw"]["qc"]["selection"]
        ss = r["audit"]
        for tag, item in r.items():
            if isinstance(item, dict) and ("models" in item or "contrasts" in item):
                add(label(c), tag, item)
                if tag in ["grip", "ipw", "gap2", "gap4"]:
                    u = dict(
                        cohort=label(c),
                        analysis=tag,
                        people=item["people"],
                        intervals=item["intervals"],
                        median_years=item["median_dt"],
                        years_Q1=item["iqr_dt"][0],
                        years_Q3=item["iqr_dt"][1],
                        raw_coverage=ss["raw_valid"]["fraction"],
                        cleaned_coverage=ss["valid"]["fraction"],
                        range_ok=ss["range_check_passed"],
                        raw_trial_agreement=ss["trial_agreement"],
                    )
                    if tag == "ipw":
                        u.update(
                            eligible_people=q["people"],
                            eligible_intervals=q["intervals"],
                            repeated=q["repeat_visits"],
                            probability=q["repeated_fraction"],
                            score_p01=q["probability_quantiles"][0],
                            score_p50=q["probability_quantiles"][1],
                            score_p99=q["probability_quantiles"][2],
                            weight_min=q["clip"][0],
                            weight_max=q["clip"][1],
                            ESS=q["ess"],
                            origin_waves=" ".join(map(str, q["origin_waves"])),
                        )
                    selection.append(u)
    for tag, t in meta.items():
        add("Meta", tag, t)
    write("grip_validation", grip)
    write("retest_IPW_and_intervals", selection)
    write("KLoSA_validation", korea)
    write("fit_QA", quality)
    audit = results["klosa"]["audit"]
    files = audit["cognitive_rebuild"]["additional_files"]
    write(
        "KLoSA_reconstruction",
        [
            dict(source=k, **{a: (" ".join(v) if a == "items" else v) for a, v in w.items()})
            for k, w in files.items()
        ],
    )
    w = audit["korea"]["waves"]
    write(
        "KLoSA_coverage",
        [
            dict(
                wave=k,
                year=q["year"],
                visits=q["visits"],
                CESD=q["selected"],
                CESD_observed=q[q["selected"]]["n"],
                core_observed=q["cog_total"]["n"],
                rebuilt_observed=sum(
                    r["valid_scores"] for r in files.values() if int(r["wave"]) == int(k)
                )
                if int(k) < 8
                else None,
            )
            for k, q in w.items()
        ],
    )
    return counts
