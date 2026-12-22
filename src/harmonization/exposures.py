"""Risk-set phenotypes for the five core panels. All joins are in memory.

Calls use the original person field only for linking, denominator counts and assigning
a person's baseline income/asset tertile. Neither rows nor keys are written out.
"""

from src.config import manifest
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.harmonization.vital_mortality import MAIN, ROOT, _get, _one, _key, _count

# Score, theoretical maximum, screening cut, economic proxy. Scores are not diagnoses.
SPECS = {
    "hrs": ("cesd", 8, 3, "atotb"),
    "elsa": ("cesd", 8, 3, "hatotb"),
    "charls": ("cesd10", 30, 10, "income_total"),
    "share": ("eurod", 12, 4, "hhatotb"),
    "mhas": ("cesd_m", 9, 5, "atotb"),
}
CARE_ITEMS = "dressa batha eata beda toilta medsa shopa moneya mealsa phonea".split()
DISEASES = "hibpe diabe cancre lunge hearte stroke arthre".split()
AGES = ["50–59", "60–69", "70–79", "80+"]


def _inputs(c, v):
    dep, _, _, money = SPECS[c]
    dx = DISEASES if c != "mhas" else "hibpe diabe cancre respe stroke arthre".split()
    recall = ["imrc8", "dlrc8"] if c == "mhas" else ["imrc", "dlrc"]
    modes = ["imrcp", "dlrcp", "imrcw", "dlrcw"] if c == "hrs" else []
    src, key = MAIN[c]
    cols = ["ragender", "raeducl", *dx, dep, *recall, *modes, money]
    d = _get(ROOT / "core" / (c + ".parquet"), [key, "wave", *cols])
    # Reindex by an explicitly checked person-wave pair rather than relying on file order.
    k = _key(v.person, c)
    d.index = pd.MultiIndex.from_arrays([_key(d[key.lower()], c), d.wave])
    idx = pd.MultiIndex.from_arrays([k, v.wave])
    if (
        not d.index.is_unique
        or not idx.is_unique
        or len(d) != len(v)
        or not idx.isin(d.index).all()
    ):
        raise ValueError("Unresolved core panel linkage")
    d = d[cols].reindex(idx).astype(float).reset_index(drop=True)
    src = "F12621" if c == "hrs" else src
    path = manifest()[src]
    names = {s.lower() for s in pq.ParquetFile(path).schema_arrow.names}
    care_waves = [int(w) for w in sorted(v.wave.unique()) if f"r{int(w)}rcany" in names]
    fields = [f"r{w}rcany" for w in care_waves]
    link = {"charls": (4, "stroke"), "elsa": (2, "hearte")}.get(c)
    if link:
        fields.append("r%d%s" % link)
    wdata = _one(_get(path, [key, *fields]), key, c, pd.Index(k))
    repairs = {}
    if link:
        wave, field = link
        raw = "r%d%s" % link
        aux = wdata[raw].to_numpy(dtype=float)
        valid = (v.wave.to_numpy() == wave) & np.isin(aux, [0.0, 1.0])
        fill = valid & d[field].isna().to_numpy()
        if np.any(valid & ~fill & (d[field].to_numpy() != aux)):
            raise ValueError("Conflicting diagnoses across harmonizations")
        d.loc[fill, field] = aux[fill]
        repairs[raw] = _count(fill.sum())
    care = np.full(len(v), np.nan)
    for w in care_waves:
        obs = v.wave.to_numpy() == w
        care[obs] = wdata[f"r{w}rcany"].to_numpy(dtype=float)[obs]
    if (~np.isin(care, [0.0, 1.0]) & np.isfinite(care)).any():
        raise ValueError("Unexpected assistance code")
    allowed = [i for i in CARE_ITEMS if not (c == "mhas" and i == "phonea")]
    difficulty = v[allowed].eq(1).any(axis=1).to_numpy()
    # Keep all measured responses until applying functional eligibility.
    if c == "hrs":
        # W14–15 scores depend on interview mode. Do not mix recall modes.
        for suffix in ("p", "w"):
            both = ["imrc" + suffix, "dlrc" + suffix]
            available = (
                v.wave.isin([14, 15]) & d[recall].isna().all(axis=1) & d[both].notna().all(axis=1)
            )
            d.loc[available, recall] = d.loc[available, both].to_numpy()
            repairs["imrc+dlrc_" + suffix] = _count(k[available].nunique())
    return d, dx, recall, k, difficulty, care, src, care_waves, repairs


def _partition(n, psy, cog):
    """Eight disjoint leaves. Main groups are {0,1,2}, {3} and {4,5,6,7}."""
    q = np.full(len(n), -1, dtype=np.int8)
    ok = np.isfinite(psy) & np.isfinite(cog)
    neither = ok & (psy == 0) & (cog == 0)
    mood = ok & (psy == 1) & (cog == 0)
    memory = ok & (psy == 0) & (cog == 1)
    both = ok & (psy == 1) & (cog == 1)
    q[neither & (n <= 1)] = 0
    q[mood & (n == 0)] = 1
    q[memory & (n == 0)] = 2
    q[neither & (n >= 2)] = 3
    q[mood & (n >= 1)] = 4
    q[memory & (n >= 1)] = 5
    q[both & (n == 0)] = 6
    q[both & (n >= 1)] = 7
    if not np.array_equal(q >= 0, ok):
        raise ValueError("Non-exhaustive phenotype partition")
    return q


def _groups(diseases, psy, cog):
    # Unknown disease fields cannot be coded as negatives. A leaf can still be
    # determined if no completion of the missing fields changes the assignment.
    lower = np.nansum(diseases, axis=1)
    upper = lower + np.isnan(diseases).sum(axis=1)
    a = _partition(lower, psy, cog)
    b = _partition(upper, psy, cog)
    a[a != b] = -1
    return a


def _positive(x, cut, low=False):
    known = np.isfinite(x) & np.isfinite(cut)
    return np.where(known, (x < cut) if low else (x >= cut), np.nan)


def _summ(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return None
    return {
        "range": [float(np.min(x)), float(np.max(x))],
        "mean": round(float(np.mean(x)), 5),
        "sd": round(float(np.std(x, ddof=1)), 5),
        "q25_median_q75": [float(y) for y in np.quantile(x, [0.25, 0.5, 0.75])],
    }


def classify(c, v, eligible, provide=False):
    """Return coded arrays and safe aggregate metadata; eligible is the start risk set."""
    if not v.index.equals(pd.RangeIndex(len(v))):
        raise ValueError("Expected a reset index")
    at = np.asarray(eligible, dtype=bool)
    d, dx, recall, key, difficult, care, source, waves, repairs = _inputs(c, v)
    dep, maximum, cut, money = SPECS[c]
    if not d[dx].isin([0.0, 1.0, np.nan]).all().all():
        raise ValueError("Non-binary disease indicator")
    sex = d.ragender.where(d.ragender.isin([0.0, 1.0]))
    edu = d.raeducl.where(d.raeducl.isin([1.0, 2.0, 3.0]))
    score = d[dep].where(d[dep].between(0, maximum)).to_numpy()
    psy = _positive(score, cut)
    psy4 = _positive(score, 4) if c in ("hrs", "elsa") else psy
    cap = 8 if c == "mhas" else 10
    pair = d[recall].where((d[recall] >= 0) & (d[recall] <= cap))
    mem = pair.sum(axis=1, min_count=2).to_numpy()
    age = v.age.to_numpy(dtype=float)
    band = pd.cut(age, [50.0, 60.0, 70.0, 80.0, np.inf], labels=AGES, right=False)
    cohort_mean, cohort_sd = float(np.nanmean(mem[at])), float(np.nanstd(mem[at], ddof=1))
    cut15 = cohort_mean - 1.5 * cohort_sd
    cut10 = cohort_mean - cohort_sd
    threshold = np.full(len(v), np.nan)
    strata = {}
    for age_name in AGES:
        for e in (1, 2, 3):
            selected = (band == age_name) & edu.eq(e).to_numpy()
            use = selected & at & np.isfinite(mem)
            n = key[use].nunique()
            desc = {"people": _count(n)}
            if n >= 10:
                mu, sd = float(np.mean(mem[use])), float(np.std(mem[use], ddof=1))
                desc.update(starts=int(use.sum()), mean=round(mu, 5), sd=round(sd, 5))
                if sd > 0:
                    threshold[selected] = mu - 1.5 * sd
                    desc["cut"] = round(mu - 1.5 * sd, 5)
                    desc["below_or_at_floor"] = bool(mu - 1.5 * sd <= 0.0)
            strata[age_name + "_edu" + str(e)] = desc
    cog = _positive(mem, threshold, low=True)
    cog15 = _positive(mem, cut15, low=True)
    cog10 = _positive(mem, cut10, low=True)
    # First eligible start, including missing values. Never borrow later financial data.
    first = v.loc[at, ["wave"]].assign(k=key[at], money=d.loc[at, money])
    base = first.sort_values("wave", kind="stable").drop_duplicates("k").set_index("k").money
    base = base.where(np.isfinite(base))
    q1, q2 = base.quantile([1 / 3, 2 / 3]).to_numpy()
    if not q1 < q2:
        raise ValueError("Tertiles cannot be separated")
    thirds = (1.0 + base.gt(q1).astype(float) + base.gt(q2).astype(float)).where(base.notna())
    wealth = key.map(thirds).astype(float)
    dis = d[dx].to_numpy()
    six = d[[j for j in dx if j != "hearte"]].to_numpy()
    group = _groups(dis, psy, cog)
    result = pd.DataFrame(
        dict(
            sex=sex,
            edu=edu,
            wealth=wealth,
            care=care,
            group=group,
            group6=_groups(six, psy, cog),
            group4=_groups(dis, psy4, cog),
            group15=_groups(dis, psy, cog15),
            group10=_groups(dis, psy, cog10),
        )
    )
    # Keep complete-case classification available for a conservative sensitivity analysis.
    complete = np.isfinite(dis).all(axis=1)
    result["group_complete"] = np.where(complete, group, -1).astype(np.int8)
    if c == "mhas" and not np.array_equal(result.group, result.group6):
        raise ValueError("Six-disease check failed")

    if provide:
        return result, dis, six, psy, psy4, mem, repairs, [float(q1), float(q2)]

    def totals(mask):
        tested = np.asarray(mask) & at
        n = key[tested].nunique()
        return {"people": _count(n), "starts": _count(tested.sum()) if n >= 10 else "<10"}

    def counts(x, codes):
        return {str(j): totals(np.asarray(x) == j) for j in codes}

    n_phys = np.nansum(dis, axis=1)
    n_phys[~complete] = np.nan
    meta = dict(
        denominator="Eligible interval starts, including death. Participants may contribute to multiple strata.",
        disease_items=dx,
        disease_count_range=_summ(n_phys[at])["range"],
        disease_complete=totals(complete),
        disease_counts=counts(n_phys, range(len(dx) + 1)),
        conventional_multimorbidity_confirmed=totals(np.nansum(dis, axis=1) >= 2),
        disease_rule="Count observed diagnoses. For incomplete histories, assign a phenotype only if the lower and upper bounds agree.",
        wide_repairs=repairs,
        wide_repairs_unit="People linked to wide diagnoses or mode-matched recall before applying eligibility criteria.",
        depression=dep,
        depression_summary=_summ(score[at]),
        depression_cut=cut,
        depression_rule="At or above the cohort screening threshold. The scales do not indicate clinical diagnoses.",
        depression_observed=totals(np.isfinite(score)),
        depression_positive=totals(psy == 1),
        depression_positive_cut4=totals(psy4 == 1) if c in ("hrs", "elsa") else None,
        depression_distribution=counts(score, range(maximum + 1)),
        recall_items=recall,
        recall_summary=_summ(mem[at]),
        cognition_rule="Require both recall scores. For the age-stratified sensitivity definition use a threshold 1.5 sample SD below the mean by decade and education, with at least ten people and positive variance."
        + (" Pair mode-specific HRS recall scores in waves 14 and 15." if c == "hrs" else "")
        + (" Preserve fractional immediate recall scores in MHAS." if c == "mhas" else ""),
        cognition_cuts=strata,
        cognition_observed=totals(np.isfinite(cog)),
        cognition_positive=totals(cog == 1),
        cognition_pooled_15=dict(cut=round(cut15, 5), **totals(cog15 == 1)),
        cognition_pooled_10=dict(cut=round(cut10, 5), **totals(cog10 == 1)),
        sex_rule="Harmonized binary sex: female 0, male 1.",
        sex_counts=counts(sex, [0, 1]),
        education_rule="Education coded low, medium or high.",
        education=counts(edu, [1, 2, 3]),
        education_missing=totals(edu.isna()),
        wealth_field=money,
        wealth_proxy="Household income" if c == "charls" else "Wealth",
        wealth_rule="First eligible within-cohort tertile, with ties assigned to the lower group. Retain negative values and missing baseline measurements."
        + (" Use income in CHARLS to avoid changing wealth units." if c == "charls" else ""),
        wealth_tertiles=[round(float(x), 4) for x in (q1, q2)],
        wealth=counts(wealth, [1, 2, 3]),
        wealth_missing=totals(wealth.isna()),
        care_source=source,
        care_waves=waves,
        care_starts_with_difficulty=totals(difficult),
        care=counts(care, [0, 1]),
        care_unknown_with_difficulty=totals(difficult & ~np.isfinite(care)),
        care_rule="Assistance at interval start. Unasked questions and missing responses do not indicate absence of help.",
        classified=totals(group >= 0),
        unclassified=totals(group < 0),
        sensitivity_valid={
            name: totals(result[name] >= 0)
            for name in ("group_complete", "group6", "group4", "group15", "group10")
        },
    )
    return result, meta
