import numpy as np
from src.harmonization.cohort_setup import CORE, STATES
from src.harmonization.runtime_utils import COHORTS, WORK, load, serial
from src.stochastic_dynamics.meta_synthesis import RAW, synth, summary
from scipy.stats import t as student, spearmanr
from scipy.special import logit, expit
from src.stochastic_dynamics.ode_engines import DRAWS


def read_cohort(c, b):
    return load(WORK / f"{c}_{b}.json")


UNSTABLE = "Unstable / Not estimable"
PAIRS = (
    [(g, "S0_clean") for g in STATES if g != "S0_clean"]
    + [(g, "G1") for g in ["PP_2+", "PC_2+", "G3_2+"]]
    + [
        ("PP_2+", "PC_2+"),
        ("G2", "G0"),
        ("PP", "G1_orig"),
        ("PP", "G0"),
        ("PP", "PC"),
        ("edu1", "edu23"),
    ]
)


def stable_root(a, b):
    # Solve logit(f) - b*f = a on the leftmost strictly stable branch.
    fold = 0.5 - np.sqrt(np.maximum(0.25 - 1 / np.maximum(b, 4.0), 0.0))
    left = (b > 4) & (logit(fold) - fold * b > a)
    lo = np.where((b > 4) & ~left, 1 - fold, 0.0)
    hi = np.where(left, fold, 1.0)
    for i in range(63):
        mid = (lo + hi) / 2
        small = mid < expit(a + b * mid)
        hi = np.where(small, hi, mid)
        lo = np.where(small, mid, lo)
    f = (lo + hi) / 2
    return np.where(np.isfinite(a + b) & (1 - b * f * (1 - f) > 1e-12), f, np.nan)


def metrics(a):
    y = dict(zip(RAW, a.T))
    base, b, t = (a[:, :3] - a[:, 3:6]).T
    y.update(delta_f=b, delta_t=t, delta0=base)
    for j, k in enumerate(["D70", "R70", "h70"]):
        y[k] = np.exp(a[:, 3 * j : 3 * j + 3] @ np.array([1.0, 0.2, 70.0]))
    y["v70"] = 0.8 * y["D70"] - 0.2 * y["R70"]
    y["t20"] = (logit(0.2) - base - 0.2 * b) / t
    for age in (65, 70, 75):
        f = stable_root(base + t * age, b)
        intensity = np.exp(a[:, 0] + a[:, 1] * f + a[:, 2] * age) + np.exp(
            a[:, 3] + a[:, 4] * f + a[:, 5] * age
        )
        k = intensity * (1 - b * f * (1 - f))
        k = np.where(k > 0, k, np.nan)
        y["root" + str(age)] = f
        y["kappa" + str(age)] = k
        y["tau" + str(age)] = 1 / k
    return y


def invalid(s):
    ci = s["delta_t"].get("ci95")
    return bool(ci is None or ci[0] < 0.005 or s["delta_f"]["estimate"] >= 6.25)


def describe_series(v, include=True):
    out = summary(v)
    out["valid_fraction"] = np.isfinite(v[1:]).mean()
    if not include:
        out.update(
            estimate=None, bootstrap_mean=None, ci95=None, se=None, p=None, z=None, status=UNSTABLE
        )
    return out


def pack(arr, adjust=False):
    y = arr if adjust else {g: metrics(t) for g, t in arr.items()}
    out = {}
    diff = {}
    for g, t in y.items():
        s = {k: describe_series(x) for k, x in t.items() if k != "t20" and np.isfinite(x[0])}
        if not adjust:
            s["t20"] = describe_series(t["t20"], not invalid(s))
            v = t["delta_f"][1:]
            s["delta_f"]["above4"] = float(np.mean(v[np.isfinite(v)] > 4))
            s["delta_f"]["above4_unconditional"] = float(np.mean(v > 4))
        out[g] = s
    for a, b in PAIRS:
        if a in y and b in y:
            z = {}
            diff[a + "_" + b] = z
            for k in out[a]:
                if k not in out[b] or k in RAW:
                    continue
                z[k] = describe_series(
                    y[a][k] - y[b][k], k != "t20" or (not invalid(out[a]) and not invalid(out[b]))
                )
    return dict(models=out, contrasts=diff)


def meta(entries):
    keep = {
        c: t
        for c, t in entries.items()
        if isinstance(t, dict)
        and t.get("estimate") is not None
        and t.get("se") is not None
        and t["se"] > 1e-12
        and np.isfinite(t["se"])
    }
    if len(keep) < 2:
        return None
    y = np.array([w["estimate"] for w in keep.values()])
    v = np.square([w["se"] for w in keep.values()])
    r = synth(y, v)
    hk = r["REML"]
    k = len(y)
    w = 1 / (v + hk["tau2"])
    mu = hk["estimate"]
    s = np.sqrt(max(1.0, hk["scale"]) / w.sum())
    a = np.array([-1, 1])
    CI = mu + a * s * student.ppf(0.975, k - 1)
    PI = mu + a * np.sqrt(hk["tau2"] + s**2) * student.ppf(0.975, k - 2) if k > 2 else None
    return dict(
        estimate=mu,
        ci95=CI,
        se=s,
        p=2 * student.sf(abs(mu) / s, k - 1),
        k=k,
        tau2=hk["tau2"],
        I2=hk["I2"],
        Q=hk["Q"],
        scale=max(1.0, hk["scale"]),
        prediction=PI,
        HKSJ=hk,
        DL=r["DL"],
        cohorts=list(keep),
    )


def bundles(entries):
    pooled = {}
    for section in ["models", "contrasts"]:
        out = pooled[section] = {}
        inputs = {}
        for c, r in entries.items():
            for g, t in r.get(section, {}).items():
                for k, s in t.items():
                    if isinstance(s, dict):
                        inputs.setdefault((g, k), {})[c] = s
        for (g, k), t in inputs.items():
            z = meta(t)
            if z is not None:
                out.setdefault(g, {})[k] = z
            elif k == "t20":
                out.setdefault(g, {})[k] = dict(status=UNSTABLE, estimate=None)
    return pooled


def cohort(c):
    def arr(k):
        with np.load(DRAWS / f"{c}_{k}.npz", allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    sen = arr("sensitivity")
    aux = arr("badl")
    t = dict(
        audit=read_cohort(c, "observed"),
        validation=read_cohort(c, "validation"),
        train=read_cohort(c, "train"),
        qc={},
    )
    for k in ["ode", "integral", "ctmc", "train", "adjust", "sensitivity", "badl"]:
        t["qc"][k] = read_cohort(c, k + "_qc")
    for k in ["ode", "integral", "ctmc"]:
        a = arr(k)
        if k == "integral":
            a.update({j.split("__")[1]: w for j, w in sen.items() if j.startswith("low__")})
        t[k] = pack(a)
    for method in ["equal", "unstrat", "same_window"]:
        a = {k.split("__")[1]: w for k, w in sen.items() if k.startswith(method + "__")}
        if method == "equal":
            a["G1_orig"] = aux.pop("equal_G1_orig")
        if a:
            t[method] = pack(a)
    t["badl"] = pack(aux)
    adj = arr("adjust")
    for k in ["state", "state_unstrat"]:
        m = {}
        for u, x in adj.items():
            if u.startswith(k + "__") and "__beta_" not in u:
                tag, g, name = u.split("__")
                m.setdefault(g, {})[name] = x
        t["adjust_" + k] = pack(m, True)
    emp = t["audit"]["empirical"]
    t["empirical"] = dict(
        models={
            g: {k: a for k, a in r.items() if isinstance(a, dict) and "estimate" in a}
            for g, r in emp.items()
        }
    )
    t["rank"] = {}
    for engine in ["ode", "integral"]:
        t["rank"][engine] = {}
        for metric in ["kappa70", "R70"]:
            u = [t[engine]["models"][g][metric]["estimate"] for g in CORE]
            t["rank"][engine][metric] = {
                p: spearmanr(u, [emp[g][p]["estimate"] for g in CORE]).statistic
                for p in ["speed", "annual_prob"]
            }
    return t


def build():
    from src.stochastic_dynamics import dynamics_estimation as dynamics

    cohorts = {c: cohort(c) for c in COHORTS}
    combined = {
        k: bundles({c: r[k] for c, r in cohorts.items() if k in r})
        for k in [
            "ode",
            "integral",
            "ctmc",
            "badl",
            "equal",
            "unstrat",
            "adjust_state",
            "adjust_state_unstrat",
            "empirical",
        ]
    }
    dynamic = {c: read_cohort(c, "dynamic") for c in COHORTS}
    eligible = [c for c in COHORTS if cohorts[c]["validation"]["eligible"]]
    dm = dynamics.pool(dynamic, eligible)
    z = dict(cohorts=cohorts, meta=combined, dynamic=dynamic, dynamic_meta=dm)
    a = combined["ode"]
    rc = sum(1 for t in cohorts.values() if t["rank"]["ode"]["kappa70"]["speed"] > 0)
    signs = all(
        a["contrasts"][g + "_S0_clean"]["kappa70"]["ci95"][1] < 0
        and a["contrasts"][g + "_S0_clean"]["tau70"]["ci95"][0] > 0
        for g in ["G1", "PP_2+"]
    )
    n = {
        g: sum(1 for t in cohorts.values() if t["ode"]["models"][g]["delta_f"]["above4"] >= 0.95)
        for g in ["overall", "S0_clean"]
    }
    z["gate"] = dict(
        gate1=signs and rc >= 4,
        rank_positive=rc,
        signs=signs,
        gate2=all(n[g] >= 4 and a["models"][g]["delta_f"]["ci95"][0] > 4 for g in n),
        strong_above4=n,
    )
    return serial(z)


def attach_grip(z):
    results = {c: read_cohort(c, "strength") for c in COHORTS + ["klosa"]}
    z["grip_validation"] = results
    z["grip_meta"] = serial(
        {
            b: bundles({c: results[c][b] for c in COHORTS if b in results[c]})
            for b in ["grip", "ipw", "gap2", "gap4", "gap4_minus_2"]
        }
    )
    return z
