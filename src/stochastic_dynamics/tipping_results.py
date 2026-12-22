"""Aggregate indicators, paired contrasts, conservative small-k inference and decision rules."""

from src.config import BOOTSTRAP_REPS


import numpy as np
import pandas as pd
from src.harmonization.cohort_setup import CORE
from src.harmonization.runtime_utils import COHORTS, OUT, WORK, load, serial
from src.stochastic_dynamics.synthesis import meta, metrics, summary
from collections import defaultdict
from src.stochastic_dynamics import tagged


def read(c, part):
    with np.load(OUT / "draws" / f"{c}_{part}.npz", allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def effect(y, flag=""):
    r = summary(y)
    if flag:
        v = y[1:][np.isfinite(y[1:])]
        r["above" + flag] = float(np.mean(v > float(flag))) if len(v) else None
    return r


def shortstats(q):
    y = metrics(q[:, :9])
    return {
        k: y[k] for k in ["delta_f", "delta_t", "D70", "R70", "h70", "root70", "kappa70", "tau70"]
    }


def row(c, label, v):
    exp, g, name = label
    lo, hi = v.get("ci95") if v.get("ci95") is not None else (None, None)
    pi = v.get("prediction") if v.get("prediction") is not None else (None, None)
    return dict(
        cohort=c,
        experiment=exp,
        group=g,
        metric=name,
        estimate=v["estimate"],
        lower=lo,
        upper=hi,
        se=v.get("se"),
        above4=v.get("above4"),
        above1=v.get("above1"),
        valid=v.get("valid"),
        k=v.get("k"),
        I2=v.get("I2"),
        tau2=v.get("tau2"),
        scale=v.get("scale"),
        PI_lower=pi[0],
        PI_upper=pi[1],
    )


def compare_info(z):
    ks = defaultdict(list)
    for a in z["calibration"]:
        ks[a["experiment"], a["group"], a["cohort"]].append(a)
    out = []
    for (ex, group, c), ls in ks.items():
        assert len(ls) == 3
        passed = [a["passed"] for a in ls]
        status = "fail" if False in passed else "unknown" if None in passed else "pass"
        out.append(
            dict(
                experiment=ex,
                group=group,
                cohort=c,
                status=status,
                windows_worse=sum(x is False for x in passed),
                windows_incomplete=sum(bool(a["missing"]) for a in ls),
            )
        )
    z["decisions"] = out


def prepare(final=True):
    z = dict(
        cohorts={},
        effects=[],
        calibration=[],
        diagnostics=[],
        likelihoods=[],
        coverage=[],
        qa_rows=[],
        paired=[],
        precision=[],
        folds=[],
    )
    stats = defaultdict(dict)

    def put(ex, g, m, r):
        stats[ex, g, m][c] = r

    def add(ex, g, y):
        for k, v in y.items():
            if not np.isfinite(v[0]):
                continue
            r = effect(v, "4" if k in ["delta_f", "delta_f_linear"] else "")
            put(ex, g, k, r)

    def contrast(ex, g, ya, yb):
        for k in ["delta_f", "D70", "R70", "kappa70", "tau70"]:
            v, w = ya[k], yb[k]
            n = min(len(v), len(w))
            put(ex, g, "diff_" + k, effect(v[:n] - w[:n]))

    def qc(ex, g, version, q):
        z["qa_rows"].append(
            dict(
                cohort=c,
                experiment=ex,
                group=g,
                version=version,
                point_ok=q.get(
                    "point_converged", q.get("converged", q.get("exact_grad", 0) < 1e-7)
                ),
                gradient_error=q.get("gradient_error", q.get("analytic_error")),
                gradient=q.get("gradient_max", q.get("exact_grad")),
                bootstrap_requested=q.get("requested") or None,
                bootstrap_success=q.get("successful"),
                bootstrap_gradient=q.get("bootstrap_gradient_max"),
                rate=q.get("rate"),
            )
        )

    prior = load(OUT / "dynamics.json")
    for c in COHORTS:
        old = prior["cohorts"][c]
        doc = z["cohorts"][c] = {
            k: load(WORK / f"{c}_{k}.json")
            for k in ["master", "mixed", "nonlinear", "extensions", "coding"]
        }
        doc["split"] = old["validation"]["split"]
        assert doc["split"]["disjoint"]
        doc["mortality"] = prior["grip_validation"][c]["death"]
        assert (
            doc["mortality"]["early_kept_all"]
            and doc["mortality"]["intervals"] == doc["master"]["overall"]["point"]["intervals"]
        )
        z["calibration"].extend(load(WORK / f"{c}_comparisons.json"))
        k0 = doc["extensions"]
        for a in k0["coverage"]["items"]:
            z["coverage"].append(
                dict(
                    cohort=c,
                    domain=a["item"],
                    names="+".join(a["fields"]),
                    **{k: v for k, v in a.items() if k not in ("item", "fields")},
                )
            )
        mats = defaultdict(dict)
        with np.load(OUT / "draws" / f"{c}_ode.npz") as a:
            for g in ["overall"] + CORE:
                mats["base"][g] = shortstats(a[g])
        for g, arr in read(c, "master").items():
            obj = doc["master"][g]
            n = 14 if c == "mhas" else 15
            y = mats["master_equation"][g] = shortstats(arr)
            chk = tagged.check_count(arr[0], n)
            assert max(chk.values()) < 1.0e-9
            obj["count_check"] = chk
            b = obj["bootstrap"]
            u = b.get("exact_check", {})
            if final:
                assert u["exact_draws"] == min(BOOTSTRAP_REPS, 200) and u["exact_gradient"] < 1e-7
            for ver in ["point", "train", "complete", "step16"]:
                v = obj[ver].copy()
                if ver == "point":
                    v.update(
                        requested=min(BOOTSTRAP_REPS, 200),
                        successful=b["successful"],
                        rate=b["rate"],
                        bootstrap_gradient_max=u.get("exact_gradient", b["max_grad"]),
                    )
                qc("master_equation", g, ver, v)
            z["precision"].append(
                dict(
                    cohort=c,
                    experiment="master_equation",
                    group=g,
                    primary=obj["point"]["delta_f"],
                    alternative=obj["step16"]["delta_f"],
                    change=obj["step16"]["delta_f"] - obj["point"]["delta_f"],
                    complete_delta_f=obj["complete"]["delta_f"],
                    intervals=obj["point"]["intervals"],
                    complete_intervals=obj["complete"]["intervals"],
                    partial_intervals=obj["partial_intervals"],
                    **u,
                    **chk,
                )
            )
            r = arr[0]
            df = r[1] - r[4]
            dt = r[2] - r[5]
            fminus = 0.5 - np.sqrt(0.25 - 1 / df) if df > 4 else None
            ages = []
            for f in [fminus, 1 - fminus] if fminus is not None else []:
                if dt > 0.005 and np.quantile(y["delta_t"][1:], 0.025) >= 0.005:
                    ages.append((np.log(f / (1 - f)) - r[0] + r[3] - df * f) / dt)
            z["folds"].append(
                dict(
                    cohort=c,
                    group=g,
                    delta_f=df,
                    delta_t=dt,
                    low_f=fminus,
                    high_f=1 - fminus if fminus else None,
                    age_low_branch=ages[0] if ages else None,
                    age_high_branch=ages[1] if ages else None,
                    status="formal only"
                    if ages
                    else "no fold"
                    if fminus is None
                    else "unstable age denominator",
                )
            )
        for tag, arr in read(c, "extensions").items():
            kind, g = tag.split("__")
            ex = (
                "index_full"
                if kind == "full"
                else (
                    "heterogeneity_education_" + kind
                    if g.endswith(("_MH", "_L"))
                    else "index_extended"
                )
            )
            mats[ex][g] = shortstats(arr)
            for qname, name in [("qc", "point"), ("train_qc", "train")]:
                qc(ex, g, name, k0[qname][kind][g])
        for tag, arr in read(c, "mixed").items():
            g, kind = tag.split("__")
            ex = "heterogeneity_frailty_" + kind
            mats[ex][g] = dict(shortstats(arr), sigma=arr[:, 9], gamma=arr[:, 10])
            item = doc["mixed"][g][kind]
            q = item["qa"]
            for v in ["point", "train", "eleven"]:
                qq = q[v].copy()
                if v == "point":
                    qq.update(
                        {
                            k: q[k]
                            for k in ["requested", "successful", "rate", "bootstrap_gradient_max"]
                        }
                    )
                qc(ex, g, v, qq)
            z["precision"].append(
                dict(
                    cohort=c,
                    experiment=ex,
                    group=g,
                    primary=arr[0, 1] - arr[0, 4],
                    alternative=q["eleven"]["parameter"][1] - q["eleven"]["parameter"][4],
                    change=q["eleven"]["delta_f_change"],
                    sigma_change=q["eleven"]["sigma_change"],
                    gamma_change=q["eleven"]["gamma_change"],
                    heldout_likelihood_error=q["heldout_likelihood_error"],
                )
            )
            for phase, score in item["scores"].items():
                z["likelihoods"].append(
                    dict(cohort=c, experiment=ex, group=g, sample=phase, **score)
                )
        for g, item in doc["nonlinear"].items():
            for k, s in item["metrics"].items():
                put("nonlinear_feedback", g, "delta_f_linear" if k == "delta_f" else k, s)
            for v in ["qa", "train_qa"]:
                qc("nonlinear_feedback", g, "point" if v == "qa" else "train", item[v])
            for phase in ["train", "holdout"]:
                t = item["scores"][phase]
                z["likelihoods"].append(
                    dict(
                        cohort=c,
                        experiment="nonlinear_feedback",
                        group=g,
                        sample="test" if phase == "holdout" else phase,
                        people=t["people"],
                        intervals=t["intervals"],
                        baseline_logLik=t["linear"]["logLik"],
                        logLik=t["quadratic"]["logLik"],
                        baseline_BIC=t["linear"]["bic"],
                        BIC=t["quadratic"]["bic"],
                        difference_BIC=t["difference"]["bic"],
                        difference_person_loss=t["difference"]["nll_per_person"],
                    )
                )
        for ex, p in mats.items():
            for g, y in p.items():
                add(ex, g, y)
                if ex != "base" and g in mats["base"]:
                    contrast(ex, g + " vs base", y, mats["base"][g])
            pairs = [("G1", "S0_clean"), ("PP_2+", "S0_clean"), ("PP_2+", "G1"), ("PP_2+", "PC_2+")]
            if ex.startswith("heterogeneity_education"):
                pairs = [(a + u, b + u) for a, b in pairs[:3] for u in ["_MH", "_L"]] + [
                    (j + "_MH", j + "_L") for j in ["S0_clean", "G1", "PP_2+"]
                ]
            for a, b in pairs:
                if a in p and b in p:
                    contrast(ex, a + " minus " + b, p[a], p[b])
    for label, entries in stats.items():
        for c, v in entries.items():
            z["effects"].append(row(c, label, v))
        a = meta(entries)
        if a is not None:
            z["effects"].append(row("pooled", label, a))
    compare_info(z)
    q = z["qa_rows"]
    z["qa"] = dict(
        fits=len(q),
        converged=sum(v["point_ok"] for v in q),
        requested=sum(v["bootstrap_requested"] or 0 for v in q),
        successful=sum(v["bootstrap_success"] or 0 for v in q),
        max_gradient=max(v["gradient"] for v in q),
        gradient_error=max(v["gradient_error"] for v in q),
        bootstrap_gradient=max(v["bootstrap_gradient"] or 0 for v in q),
        step_gap=max(
            abs(x["change"]) for x in z["precision"] if x["experiment"] == "master_equation"
        ),
        gh_gap=max(
            abs(x["change"]) for x in z["precision"] if x["experiment"] != "master_equation"
        ),
    )
    assert (
        max(z["qa"][v] for v in ["gradient_error", "bootstrap_gradient", "max_gradient"]) < 1.0e-7
    )
    assert len(z["calibration"]) == 3 * len(z["decisions"])
    return serial(z)


def tables(z):
    q = pd.DataFrame(z["effects"])
    for name, pre in [
        ("mechanism_master_equation", ("master_equation", "base")),
        ("mechanism_FI_full_and_extended", ("index_",)),
        ("mechanism_reserve_and_frailty_re", ("heterogeneity_",)),
        ("mechanism_nonlinear_f2", ("nonlinear_feedback",)),
    ]:
        q[q.experiment.str.startswith(pre)].to_csv(
            OUT / "tables" / (name + ".csv"), encoding="utf-8-sig", index=False
        )
    for name, key in [
        ("mechanism_holdout_calibration_comparison", "calibration"),
        ("mechanism_holdout_verdict", "decisions"),
        ("mechanism_formal_folds", "folds"),
        ("mechanism_field_audit", "coverage"),
        ("mechanism_likelihoods_BIC", "likelihoods"),
        ("mechanism_fits", "qa_rows"),
        ("mechanism_precision", "precision"),
    ]:
        pd.DataFrame(z[key]).to_csv(
            OUT / "tables" / (name + ".csv"), encoding="utf-8-sig", index=False
        )
    profiles = []
    for c, v in z["cohorts"].items():
        for g, t in v["nonlinear"].items():
            for rec in t["profile"]:
                row0 = dict(
                    cohort=c,
                    group=g,
                    f=rec["f"],
                    sim_lo=rec["simultaneous95"][0],
                    sim_hi=rec["simultaneous95"][1],
                )
                for name in ["delta_eff", "M"]:
                    x = rec[name]
                    row0[name] = x["estimate"]
                    row0[name + "_lo"], row0[name + "_hi"] = x["ci95"]
                profiles.append(row0)
    pd.DataFrame(profiles).to_csv(
        OUT / "tables/quadratic_profile.csv", encoding="utf-8-sig", index=False
    )
