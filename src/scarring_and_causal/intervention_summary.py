"""Counterfactual comparisons with paired, additive pooling."""

import csv

import numpy as np
from scipy.special import ndtr

from src.config import BOOTSTRAP_REPS
from src.harmonization.panel_builder import COHORTS
from src.harmonization.runtime_utils import dump, load

from .counterfactual_ipsi_lmtp import LABELS, POL, SUB
from .intervention_estimation import DRAWS, codefile, jobs
from .paths import OUT, WORK
from .pooling import infer, weights_for

TABLE = OUT / "tables"
EF = "ipsi_lmtp_gformula_3state_effects.csv"
CA = "natural_course_calibration_and_weights_qa.csv"
STATES = ["independent", "limited", "death"]


def labels():
    # Match every policy to its own natural course, including the logit LMTP.
    ref = {method: j for j, (method, policy, _) in enumerate(LABELS) if policy == "Natural"}
    assert len(ref) == 6 and set(ref) == {m for m, _, _ in LABELS}
    assert len(set(LABELS)) == len(LABELS) == 45
    assert list(SUB) == ["all", "independent", "limited"]
    return ref


def coverage(code, h, name, use=()):
    if h != 2:
        return ""
    if code == "charls_w5" and name == "F":
        return "extrapolated_W5: CHARLS W5 has no observed live F. Regression extrapolates. IPW covers supported waves only. Excluded from pooling."
    if name == "BADL" and (code == "charls_w5" or "charls_w5" in use):
        return "CHARLS scheduled endpoints through W5. Five-item BADL."
    if name == "F" and (code == "charls" or "charls" in use):
        return "CHARLS scheduled endpoints through W4. No selection on observed endpoint."
    return ""


def population(code, h, name):
    if code == "charls_w5" and name == "F":
        return "extrapolated_W5"
    if code == "elsa9":
        return "survivor_sensitivity"
    if code == "pooled3":
        return "three_cohort_comparison"
    if h == 4 and code in ("share", "charls"):
        return "extension"
    return "primary_set"


def balanced(v, scale, target):
    x = np.asarray(v) * scale
    units = np.floor(x).astype(int)
    d = target - units.sum()
    assert 0 <= d <= len(x)
    units[np.argsort(units - x, kind="stable")[:d]] += 1
    assert units.sum() == target
    return units


def save(path, rows):
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def load_all(selected):
    archive = {}
    qa = {}
    merr = 0.0
    derr = 0.0
    valid = True
    ref = labels()
    for code, h, spec in selected:
        tag = codefile(code, h, spec)
        meta = load(WORK / (tag + ".json"))
        with np.load(DRAWS / (tag + ".npz"), allow_pickle=False) as raw:
            item = {k: raw[k] for k in raw.files}
        assert set(item) == {"risk", "diagnostics", "calibration", "censor"}
        assert all(x.shape[0] == BOOTSTRAP_REPS + 1 and np.isfinite(x).all() for x in item.values())
        x = item["risk"]
        assert x.shape == (
            BOOTSTRAP_REPS + 1,
            3,
            len(LABELS),
            len(meta["outcomes"]),
            2 if code == "elsa9" else 3,
        )
        assert (
            meta["requested"] == meta["completed"] == BOOTSTRAP_REPS and meta["max_gradient"] < 1e-7
        )
        assert meta["point_in_bounds"] and all(k["integer_support"] for k in meta["design"])
        assert (meta["cohort"], meta["horizon"], meta["spec"]) == (code, h, spec)
        assert set(meta["by_stratum"]) == set(SUB)
        names = meta["outcomes"]
        expected = ["F" if h == 2 else "BADL"] if code == "charls" else ["F", "BADL"]
        assert names == expected
        assert item["diagnostics"].shape == (BOOTSTRAP_REPS + 1, 3, len(POL), len(names), 2)
        assert item["calibration"].shape == (BOOTSTRAP_REPS + 1, 3, 4)
        nblocks = (len(names) + int(h == 4)) * ((3 if h == 2 else 2) if code == "share" else 1)
        assert item["censor"].shape == (BOOTSTRAP_REPS + 1, 3, nblocks, 4)
        valid = valid and meta["all_in_bounds"]
        merr = max(merr, float(np.max(abs(x.sum(-1) - 1))))
        for j, (method, _, _) in enumerate(LABELS):
            derr = max(derr, float(np.max(abs((x[:, :, j] - x[:, :, ref[method]]).sum(-1)))))
        qa[tag] = meta
        archive[code, h, spec] = item, meta
    assert max(merr, derr) < 1e-12
    return archive, dict(
        fits=qa,
        max_raw_mass_error=merr,
        max_raw_additive_error=derr,
        all_bootstrap_inside_simplex=valid,
    )


def calrows(archive):
    out = []
    ref = labels()
    for (code, h, spec), (a, meta) in archive.items():
        co = dict(cohort=code, horizon=h, spec=spec)
        for j, g in enumerate(SUB):
            design = meta["by_stratum"][g]["design"]
            for o, name in enumerate(meta["outcomes"]):
                d = dict(
                    **co,
                    outcome=name,
                    subgroup=g,
                    scope="conditional_alive" if code == "elsa9" else "competing",
                    population=population(code, h, name),
                    coverage_note=coverage(code, h, name),
                )
                sig = a["calibration"][:, j]
                px = a["risk"][:, j, ref["gformula"], o]
                xx = a["risk"][:, j, ref["IPW"], o]
                assert np.max(abs(xx.sum(1) - 1)) < 1.0e-12 and np.max(abs(px.sum(1) - 1)) < 1.0e-12
                pairs = [(sym, px[:, i], xx[:, i]) for i, sym in enumerate(STATES[: px.shape[-1]])]
                pairs.append(("high_t1", sig[:, 0], sig[:, 1]))
                if h == 4:
                    pairs.append(("high_t2", sig[:, 2], sig[:, 3]))
                for y, m, t in pairs:
                    assert 0 <= m[0] <= 1 and 0 <= t[0] <= 1
                    bias = m - t
                    extra = {}
                    if y in STATES:
                        for method in ["LMTP", "LMTP_logit"]:
                            value = a["risk"][:, j, ref[method], o, STATES.index(y)]
                            gap = value - t
                            extra[method + "_natural"] = value[0]
                            extra[method + "_abs_bias_pp"] = 100 * abs(gap[0])
                            extra[method + "_within_2pp"] = bool(abs(gap[0]) <= 0.02)
                    out.append(
                        dict(
                            record="calibration",
                            **d,
                            state=y,
                            predicted=m[0],
                            observed=t[0],
                            **extra,
                            signed_bias=bias[0],
                            absolute_bias=abs(bias[0]),
                            abs_per_1000=abs(bias[0]) * 1000,
                            signed_bias_pp=100 * bias[0],
                            absolute_bias_pp=100 * abs(bias[0]),
                            within_1pp=bool(abs(bias[0]) <= 0.01),
                            within_2pp=bool(abs(bias[0]) <= 0.02),
                            bias_lower=np.quantile(bias[1:], 0.025),
                            bias_upper=np.quantile(bias[1:], 0.975),
                            cal_gate="finite_mass_verified_report_all_deviations",
                        )
                    )
                diag = a["diagnostics"][:, j, :, o, :]
                for l, (pol, delta) in enumerate(POL):
                    ess = diag[:, l, 0]
                    mx = diag[:, l, 1]
                    out.append(
                        dict(
                            record="weights",
                            **d,
                            policy=pol,
                            delta=delta,
                            ESS=ess[0],
                            max_weight=mx[0],
                            ESS_boot_min=ess[1:].min(),
                            weight_boot_max=mx[1:].max(),
                        )
                    )
            # Each baseline stratum has its own retention fit and truncation.
            wave = list(range(5, 8)) if h == 2 else list(range(5, 7))
            cur = 0
            for t in range(1, 1 + h // 2):
                for k in ["score2"] if h == 4 and t == 1 else meta["outcomes"]:
                    absent = design[t - 1]["zero_live_coverage_by_wave"][
                        0 if k == "score2" else meta["outcomes"].index(k)
                    ]
                    for v in wave if code == "share" else [None]:
                        raw = a["censor"][:, j, cur, :]
                        cur += 1
                        out.append(
                            dict(
                                record="censor",
                                **co,
                                outcome=k,
                                decision=t,
                                subgroup=g,
                                population=population(code, h, k),
                                coverage_note=coverage(code, h, k),
                                source_wave=v + t - 1 if v else None,
                                retention=raw[0, 0],
                                stabilized_p01=raw[0, 1],
                                stabilized_p99=raw[0, 2],
                                max_calibrated_ipcw=raw[0, 3],
                                maximum_boot_calibrated_ipcw=raw[1:, 3].max(),
                                no_live_assessment_waves="|".join(map(str, absent)),
                            )
                        )
            assert cur == a["censor"].shape[2]
    return out


def combinations(archive):
    for (code, h, spec), (a, meta) in archive.items():
        for o, name in enumerate(meta["outcomes"]):
            yield code, h, spec, name, [code], a["risk"][None, :, :, :, o, :]
    for spec in ("main", "lag", "behavior"):
        for pool, h, cohorts in [
            ("pooled", 2, COHORTS),
            ("pooled", 4, ["hrs", "elsa"]),
            ("pooled3", 4, ["hrs", "elsa", "share"]),
        ]:
            for name in ("F", "BADL"):
                use = []
                data = []
                for c in cohorts:
                    # One source per contributing cohort. Never use W5 F in a pool.
                    if c == "charls" and name == "BADL":
                        c = "charls_w5"
                    if (c, h, spec) not in archive:
                        continue
                    a, meta = archive[c, h, spec]
                    assert population(c, h, name) != "extrapolated_W5"
                    use.append(c)
                    data.append(a["risk"][:, :, :, meta["outcomes"].index(name), :])
                if len(use) < 2 or (pool == "pooled3" and len(use) != 3):
                    continue
                yield pool, h, spec, name, use, np.stack(data)


def fmt_w(w):
    return "|".join(f"{x:.15g}" for x in w)


def fixed(before, after, diff, natural, target):
    """Joint fixed-effect display. The anchor is independence, as in REML.

    Component-specific IVW estimates are provided for univariate checks only.
    The FE fields without 'component' apply one common weight vector to all
    endpoints and use each endpoint's own variance for the normal intervals.
    """
    anchor = before if natural else diff
    var = np.maximum(np.var(anchor[:, 1:, :], axis=1, ddof=1), 1.0e-24)
    inv = 1.0 / var
    weights = inv / inv.sum(0, keepdims=True)
    w = weights[:, 0]
    assert abs(w.sum() - 1.0) < 1.0e-12
    mu = w @ diff[:, 0]
    nat = w @ before[:, 0]
    new = w @ after[:, 0]
    mass = max(abs(new.sum() - target), abs(nat.sum() - target))
    err = max(abs(mu.sum()), np.max(abs(new - nat - mu)))
    assert max(mass, err) < 1.0e-12
    if target:
        assert np.all(new >= -1.0e-10) and np.all(new <= 1.0 + 1.0e-10)
    rounding = balanced(mu, 10000, 0)
    rd = balanced(mu, 1000, 0)
    post = balanced(new, 10000, target * 10000)
    pre = balanced(nat, 10000, target * 10000)
    z = 1.959963984540054
    sd = np.sqrt((w * w) @ var)
    sdcomp = 1.0 / np.sqrt(inv.sum(0))
    comp = (weights * diff[:, 0]).sum(0)
    rows = []
    for i, y in enumerate(mu):
        se = 0.0 if natural else sd[i]
        sec = 0.0 if natural else sdcomp[i]
        lo = y - z * se
        hi = y + z * se
        out = dict(
            FE_shared_weights=fmt_w(w),
            FE_estimate=y,
            FE_se=se,
            FE_lower=lo,
            FE_upper=hi,
            FE_p=2 * ndtr(-abs(y) / se) if se else None,
            FE_difference_3dp=f"{rd[i] / 1000:.3f}",
            FE_delta_per_1000=f"{rounding[i] / 10:.1f}",
            FE_lower_per_1000=f"{lo * 1000:.1f}",
            FE_upper_per_1000=f"{hi * 1000:.1f}",
            FE_natural=nat[i],
            FE_intervention=new[i],
            FE_natural_per_1000=f"{pre[i] / 10:.1f}",
            FE_intervention_per_1000=f"{post[i] / 10:.1f}",
            FE_component_weights=fmt_w(weights[:, i]),
            FE_component_estimate=comp[i],
            FE_component_se=sec,
            FE_component_lower=comp[i] - z * sec,
            FE_component_upper=comp[i] + z * sec,
            FE_component_p=2 * ndtr(-abs(comp[i]) / sec) if sec else None,
        )
        if natural:
            nc = weights[:, i] @ before[:, 0, i]
            out.update(
                FE_natural_lower=nat[i] - z * sd[i],
                FE_natural_upper=nat[i] + z * sd[i],
                FE_component_natural=nc,
                FE_component_natural_lower=nc - z * sdcomp[i],
                FE_component_natural_upper=nc + z * sdcomp[i],
            )
        rows.append(out)
    return rows, mass, err


def add_parallel_columns(rows):
    # Keep the complete pooled3 rows and also align the comparison next to k=2.
    def key(r):
        return tuple(
            r[k] for k in ("spec", "outcome", "subgroup", "method", "policy", "delta", "state")
        )

    extended = {key(r): r for r in rows if r["cohort"] == "pooled3"}
    if not extended:
        return
    matched = 0
    for r in rows:
        if r["cohort"] != "pooled" or r["horizon"] != 4 or key(r) not in extended:
            continue
        other = extended[key(r)]
        matched += 1
        assert other["included"] == "hrs|elsa|share" and r["included"] == "hrs|elsa"
        for col in (
            "estimate",
            "lower",
            "upper",
            "delta_per_1000",
            "lower_per_1000",
            "upper_per_1000",
            "natural",
            "intervention",
        ):
            r["pooled3_" + col] = other[col]
    assert matched == len(extended)


def effects(archive, stats):
    rows = []
    mass = 0.0
    sumerr = 0.0
    nprimary = 0
    fmass = 0.0
    ferr = 0.0
    refs = labels()
    for code, h, spec, name, use, z in combinations(archive):
        k = len(use)
        ns = z.shape[-1]
        base = dict(
            cohort=code,
            horizon=h,
            spec=spec,
            outcome=name,
            scope="conditional_alive" if code == "elsa9" else "competing",
            included="|".join(use),
            coverage_note=coverage(code, h, name, use),
            population=population(code, h, name),
        )
        for g, sb in enumerate([*SUB, "limited_minus_independent"]):
            a = z[:, :, g] if g < 3 else z[:, :, 2] - z[:, :, 1]
            for j, (method, pol, delta) in enumerate(LABELS):
                ref = refs[method]
                before = a[:, :, ref]
                after = a[:, :, j]
                diff = after - before
                if pol == "Natural" and g == 3:
                    continue
                anchor = diff if pol != "Natural" else before
                w = weights_for(anchor[:, :, 0]) if k > 1 else np.ones(1)
                mu = w @ diff[:, 0]
                nat = w @ before[:, 0]
                new = w @ after[:, 0]
                target = int(g < 3)
                mass = max(mass, abs(new.sum() - target), abs(nat.sum() - target))
                sumerr = max(sumerr, abs(mu.sum()), abs(new - nat - mu).max())
                if g < 3:
                    assert min(new) >= -1e-10 and max(new) <= 1.0 + 1e-10
                rounding = balanced(mu, 10000, 0)
                rd = balanced(mu, 1000, 0)
                post = balanced(new, 10000, target * 10000)
                pre = balanced(nat, 10000, target * 10000)
                if k > 1:
                    fe, fm, ff = fixed(before, after, diff, pol == "Natural", target)
                    fmass = max(fmass, fm)
                    ferr = max(ferr, ff)
                for l, s in enumerate(STATES[:ns]):
                    raw = diff[:, :, l]
                    u = infer(raw[0]) if k == 1 else infer(raw, shared=w)
                    assert u["valid"] == BOOTSTRAP_REPS and abs(u["estimate"] - mu[l]) < 1.0e-11
                    if k > 1 and pol != "Natural":
                        assert u["df"] == k - 1 and u["hk_scale"] >= 1
                    if g == 0 and spec == "main" and code == "pooled" and name == "F":
                        nprimary += 1
                    point = dict(
                        **base,
                        subgroup=sb,
                        method=method,
                        policy=pol,
                        delta=delta,
                        state=s,
                        estimand="difference_in_effects" if g == 3 else "risk_difference",
                        natural=nat[l],
                        intervention=new[l],
                        difference_3dp=f"{rd[l] / 1000:.3f}",
                        delta_per_1000=f"{rounding[l] / 10:.1f}",
                        lower_per_1000=f"{u['lower'] * 1000:.1f}",
                        upper_per_1000=f"{u['upper'] * 1000:.1f}",
                        natural_per_1000=f"{pre[l] / 10:.1f}",
                        intervention_per_1000=f"{post[l] / 10:.1f}",
                        **u,
                    )
                    if k > 1:
                        point["REML_shared_weights"] = fmt_w(w)
                        point.update(fe[l])
                    if pol == "Natural":
                        nc = before[:, :, l]
                        qa = infer(nc[0]) if k == 1 else infer(nc, shared=w)
                        point.update(natural_lower=qa["lower"], natural_upper=qa["upper"])
                    rows.append(point)
    # The primary estimand is a paired difference, including subgroup interactions.
    assert max(mass, sumerr, fmass, ferr) < 1.0e-12
    add_parallel_columns(rows)
    stats.update(
        effect_rows=len(rows),
        primary_plot_pool_rows=nprimary,
        max_pooled_additive_error=sumerr,
        max_pooled_mass_error=mass,
        max_FE_additive_error=ferr,
        max_FE_mass_error=fmass,
        fixed_effect="FE columns use common inverse within-cohort variance weights for independence with state-specific normal intervals. FE_component columns are univariate IVW checks only and are not used to add states. Natural rows show zero change and the risk in FE_natural.",
        pooling_sets="pooled at 4 years uses HRS and ELSA W1–6. pooled3 adds SHARE. The 2-year F pool includes only CHARLS scheduled through W4. The 2-year BADL pool uses CHARLS through W5 when available.",
    )
    return rows


def calibration_summary(gate):
    """Worst absolute error per display set, stratum and measurement type."""
    summary = []
    for label, keep in [
        (
            "primary_F",
            lambda r: (
                r["spec"] == "main" and r["outcome"] == "F" and r["population"] == "primary_set"
            ),
        ),
        ("all_except_extrapolated_W5", lambda r: r["population"] != "extrapolated_W5"),
        ("extrapolated_W5", lambda r: r["population"] == "extrapolated_W5"),
        ("all_specifications", lambda r: True),
    ]:
        for g in SUB:
            for part in ("endpoint", "symptoms"):
                subset = [
                    r
                    for r in gate
                    if keep(r)
                    and r["subgroup"] == g
                    and (r["state"].startswith("high_") == (part == "symptoms"))
                ]
                if not subset:
                    continue
                worst = max(subset, key=lambda r: float(r["absolute_bias"]))
                d = float(worst["absolute_bias"])
                summary.append(
                    dict(
                        analysis_set=label,
                        subgroup=g,
                        measure_type=part,
                        max_absolute_bias=d,
                        max_absolute_bias_pp=100 * d,
                        within_1pp=d <= 0.01,
                        within_2pp=d <= 0.02,
                        largest_at={
                            k: worst[k] for k in ("cohort", "horizon", "spec", "outcome", "state")
                        },
                        predicted=float(worst["predicted"]),
                        observed=float(worst["observed"]),
                    )
                )
    return summary


def build(selected=None):
    archive, stats = load_all(selected or jobs())
    cal = calrows(archive)
    TABLE.mkdir(exist_ok=True)
    save(TABLE / CA, cal)
    with (TABLE / CA).open(encoding="utf-8-sig", newline="") as f:
        back = list(csv.DictReader(f))
        assert len(back) == len(cal)
        gate = [r for r in back if r["record"] == "calibration"]
        assert gate and all(np.isfinite(float(u["absolute_bias"])) for u in gate)
        for u in gate:
            d = abs(float(u["predicted"]) - float(u["observed"]))
            assert abs(float(u["absolute_bias_pp"]) - 100 * d) < 1.0e-12
            assert u["within_1pp"] == str(d <= 0.01) and u["within_2pp"] == str(d <= 0.02)
    stats.update(
        calibration_rows=len(gate),
        diagnostic_table_rows=len(cal),
        calibration_before_effects=True,
        calibration_summary=calibration_summary(gate),
        max_abs_bias=max(float(u["absolute_bias"]) for u in gate),
        max_primary_abs_bias=max(
            float(u["absolute_bias"])
            for u in gate
            if u["spec"] == "main"
            and u["subgroup"] == "all"
            and u["outcome"] == "F"
            and u["population"] == "primary_set"
        ),
    )
    rows = effects(archive, stats)
    save(TABLE / EF, rows)
    stats["bootstrap_specifications"] = len(archive)
    stats["bootstrap_refits"] = sum(r["completed"] for r in stats["fits"].values())
    stats["policy_order"] = LABELS
    stats["subgroups"] = SUB
    stats["states"] = STATES
    dump(WORK / "intervention_qa.json", stats)
    print(
        "Intervention tables",
        len(cal),
        len(rows),
        stats["max_raw_mass_error"],
        stats["max_pooled_additive_error"],
        flush=True,
    )
    return stats
