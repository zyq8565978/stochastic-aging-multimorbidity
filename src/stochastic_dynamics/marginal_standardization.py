"""Identical interval design and households, joint two-way ODE fit.
The mortality factor has no shared coefficients and is reused exactly from the original marginal fit.
"""

from src.config import BOOTSTRAP_REPS


import numpy as np
import pandas as pd
from src.harmonization.cohort_setup import CORE, morbidity, setup
from src.harmonization.runtime_utils import COHORTS, OUT, WORK, describe, dump, load, seed, serial
from src.stochastic_dynamics.ode_model import precondition, weights
from src.stochastic_dynamics.ode_engines import B, DRAWS, numerical, ode_map, solve_model
from src.stochastic_dynamics.blocks import Block
from src.stochastic_dynamics.synthesis import meta, summary


GROUPS = CORE[1:] + ["edu1", "edu23"]
CONTRASTS = [(1, 0), (2, 0), (1, 2), (3, 0), (4, 5)]
MEAS = ["D70", "R70", "v70", "delta_f"]
TAGS = ["state", "state_unstrat"]


def cohortset(c, d, tag):
    s = d.loc[d[tag].isin(CORE[1:]) & d.disease_n.ge(2) & d.edu.notna() & d.sex.notna()].copy()
    X = pd.DataFrame(
        dict(
            base=1,
            PP=s[tag].eq("PP_2+"),
            PC=s[tag].eq("PC_2+"),
            G3=s[tag].eq("G3_2+"),
            low=s.edu.eq(1),
            three=s.disease_n.eq(3),
            four_plus=s.disease_n.ge(4),
            male=s.sex.eq(1),
        ),
        index=s.index,
    ).astype(float)
    for k in morbidity(c):
        X[k] = s[k]
    assert np.linalg.matrix_rank(X.T @ X) == len(X.columns)
    assert np.isfinite(X.to_numpy()).all() and X.isin([0, 1]).all().all()
    return s, X


class TwoWay:
    def __init__(self, s, X):
        self.n = len(s)
        self.p = X.shape[1]
        self.live = i = np.flatnonzero(~s.dead.to_numpy())
        x = X.to_numpy()
        z = x[i]
        F = 4 * (s.f.to_numpy()[i] - 0.2)
        A = (s.age.to_numpy()[i] - 70) * 0.1
        self.time = s.dt.to_numpy()[i]
        self.des = np.ascontiguousarray(
            np.column_stack([z, z[:, :5] * F[:, None], z[:, :5] * A[:, None]])
        )
        self.tv = np.ascontiguousarray(z[:, :5])
        self.events = np.ascontiguousarray(s[["n00", "n01", "n11", "n10"]].to_numpy(float)[i].T)
        self.y = self.events
        self.m = self.des.shape[1]

    def set(self, w):
        self.y = self.events * w[self.live]

    def eval_terms(self, b):
        x = b.reshape(2, self.m)
        ld, lr = x @ self.des.T
        td, tr = x[:, -5:] @ self.tv.T
        return ode_map(ld, lr, td, tr, self.time, 8)

    def __call__(self, b):
        if np.max(abs(b)) > 55:
            return 1.0e10 + b @ b, 2 * b
        p, q, u, v, w, x, y, z, r, s = self.eval_terms(b)
        a, j, l, k = self.y
        if not (p.min() > 0 and q.min() > 0 and p.max() < 1 and q.max() < 1):
            return 1.0e10 + b @ b, 2 * b
        ll = a @ np.log1p(-p) + l @ np.log1p(-q) + j @ np.log(p) + k @ np.log(q)
        L = j / p - a / (1 - p)
        M = k / q - l / (1 - q)
        g = np.array([L * u + M * w, L * v + M * x]) @ self.des
        g[:, -5:] += np.array([L * y + M * r, L * z + M * s]) @ self.tv
        return -ll / self.n, -g.ravel() / self.n


def standardize(arr, p, distinct, bc):
    # Collapsing identical covariate patterns is exactly equivalent to row averaging.
    out = np.empty((len(arr), len(GROUPS), 4))
    for j in range(6):
        Z = distinct.copy()
        if j <= 3:
            Z[:, 1:4] = 0.0
            if j > 0:
                Z[:, j] = 1.0
        else:
            Z[:, 4] = float(j == 4)
        deriv = 0.0
        for k, u in enumerate(np.split(arr, 2, axis=1)):
            mult = np.exp(u[:, :p] @ Z.T) * bc
            intensity = mult.sum(1)
            out[:, j, k] = intensity
            deriv = (
                deriv
                + (1 if k == 0 else -1)
                * np.sum(mult * (4 * u[:, p : p + 5] @ Z[:, :5].T), axis=1)
                / intensity
            )
        out[:, j, 3] = deriv
        out[:, j, 2] = 0.8 * out[:, j, 0] - 0.2 * out[:, j, 1]
    return out


def fit(c, tag, d, n, old, ref):
    s, X = cohortset(c, d, tag)
    labels = list(X)
    p = len(labels)
    cluster = s.cluster.to_numpy(int)
    Q = X.to_numpy().astype(int) @ (1 << np.arange(p))
    _, idx, codes = np.unique(Q, return_index=True, return_inverse=True)
    codes = codes.ravel()
    distinct = X.to_numpy()[idx]
    m = len(distinct)
    bc = np.zeros((B + 1, m))
    obj = TwoWay(s, X)
    death = Block(s, 2, X, labels[:5])
    assert death.labels == labels and death.slopes == labels[:5]
    spec = ref["labels"]
    assert all(v["intercepts"] == labels and v["slopes"] == labels[:5] for v in spec.values())
    for k, x in describe(s).items():
        assert ref["qc"]["D"][k] == x
    saved = np.column_stack([old[tag + "__beta_" + k] for k in ("D", "R")])
    mortality = old[tag + "__beta_h"]
    assert np.isfinite(mortality).all() and np.isfinite(saved).all()
    ini = saved[0].copy()
    res, ok = solve_model(obj, ini)
    if not ok:
        res, ok = solve_model(obj, res.x, precondition(obj, res.x))
    assert ok
    err = numerical(obj, res.x)
    assert err < 1.0e-8
    H = precondition(obj, res.x)
    arr = np.full_like(saved, np.nan)
    arr[0] = res.x
    norms = []
    mortgrad = []
    print(c, tag, "point OK", format(err, ".2e"), flush=True)
    for i in range(B + 1):
        w = weights(seed(c), i - 1, n)[cluster] if i else np.ones(len(s))
        bc[i] = np.bincount(codes, weights=w, minlength=m)
        death.set(w)
        _, mg = death(mortality[i])
        mortgrad.append(max(abs(mg)) / len(s))
        if not i:
            continue
        obj.set(w)
        b, ok = solve_model(obj, res.x, H, True)
        if not ok:
            b, ok = solve_model(obj, b.x, None, True)
        if not ok:
            raise ArithmeticError("joint bootstrap")
        arr[i] = b.x
        norms.append(float(max(abs(b.jac))))
        if i % 100 == 0:
            print(c, tag, i, "of", B, flush=True)
    bc /= bc.sum(1)[:, None]
    assert max(mortgrad) < 1e-7
    out = standardize(arr, p, distinct, bc)
    check = standardize(saved, p, distinct, bc)
    target = np.stack(
        [np.column_stack([old[tag + "__" + g + "__" + k] for k in MEAS]) for g in GROUPS], axis=1
    )
    match = float(np.max(abs(check - target)))
    assert match < 1e-10
    # Independent row-wise point validation at f=.20, age 70.
    row_error = 0.0
    for j in range(6):
        z = X.to_numpy().copy()
        if j < 4:
            z[:, 1:4] = 0
            if j:
                z[:, j] = 1
        else:
            z[:, 4] = int(j == 4)
        beta = arr[0].reshape(2, p + 10)
        pred = np.exp(z @ beta[:, :p].T)
        sl = np.sum(pred * (z[:, :5] @ beta[:, p : p + 5].T * 4), axis=0) / pred.sum(0)
        D, R = pred.mean(0)
        row_error = max(row_error, max(abs(out[0, j] - [D, R, 0.8 * D - 0.2 * R, sl[0] - sl[1]])))
    assert row_error < 1e-10
    assert np.isfinite(out).all()
    qc = dict(
        **describe(s),
        coefficients_per_block=p + 10,
        intercepts=labels,
        slopes=labels[:5],
        point_converged=ok,
        point_gradient=max(abs(res.jac)),
        analytic_error=err,
        requested=B,
        successful=len(norms),
        rate=len(norms) / B,
        bootstrap_gradient=max(norms),
        saved_h_gradient=max(mortgrad),
        distribution=ref["distribution"],
        row_error=row_error,
        archived_standardization_error=match,
        loglik_function=-len(s) * res.fun,
    )
    return np.column_stack([arr, mortality]), out, qc


def run(c):
    d, v, *_ = setup(c)
    n = int(v.cluster.max() + 1)
    old = load(OUT / "dynamics.json")["cohorts"][c]["qc"]["adjust"]
    qc = {}
    out = {}
    with np.load(OUT / "draws" / f"{c}_adjust.npz", allow_pickle=False) as src:
        for tag in TAGS:
            a, r, qc[tag] = fit(c, tag, d, n, src, old[tag])
            out[tag + "__beta"] = a[1:]
            out[tag + "__beta_point"] = a[0]
            out[tag + "__margins"] = r[1:]
            out[tag + "__margins_point"] = r[0]
    from .screening import check_joint

    check_joint(out, c)
    np.savez_compressed(DRAWS / f"{c}_joint.npz", **out)
    dump(WORK / f"{c}_standardized_fit.json", qc)
    return True


def collect():
    old = load(OUT / "dynamics.json")
    rows = []
    qa = {c: load(WORK / f"{c}_standardized_fit.json") for c in COHORTS}
    cache = {}
    for c in COHORTS:
        with np.load(DRAWS / f"{c}_joint.npz", allow_pickle=False) as f:
            for t in TAGS:
                p = qa[c][t]["coefficients_per_block"]
                assert f[t + "__beta"].shape == (BOOTSTRAP_REPS, 3 * p)
                cache[c, t] = np.concatenate([f[t + "__margins_point"][None], f[t + "__margins"]])
                assert cache[c, t].shape == ((BOOTSTRAP_REPS + 1), 6, 4)
                assert np.isfinite(cache[c, t]).all()

    def add(c, t, h, m, z):
        ci = z["ci95"]
        pred = z.get("prediction")
        row = dict(
            cohort=c,
            threshold=t,
            contrast=h,
            metric=m,
            estimate=z["estimate"],
            lower=ci[0],
            upper=ci[1],
            se=z["se"],
            p=z["p"],
            valid=z.get("valid"),
            k=z.get("k"),
            tau2=z.get("tau2"),
            I2=z.get("I2"),
            hk_scale=z.get("scale"),
            PI_lower=pred[0] if pred is not None else None,
            PI_upper=pred[1] if pred is not None else None,
        )
        for model in ["HKSJ", "DL"]:
            q = z.get(model)
            if q:
                for key in ["estimate", "se", "p", "tau2", "scale"]:
                    row[model + "_" + key] = q.get(key)
                row[model + "_lower"], row[model + "_upper"] = q["ci95"]
        prior = old["meta"] if c == "pooled" else old["cohorts"][c]
        row["reference_integral_adjusted"] = prior["adjust_" + t]["contrasts"][h][m]["estimate"]
        if h != "edu1_edu23":
            row["reference_unadjusted_ode"] = prior["ode" if t == "state" else "unstrat"][
                "contrasts"
            ][h][m]["estimate"]
        rows.append(row)

    for t in TAGS:
        for a, b in CONTRASTS[: 5 if t == "state" else 4]:
            name = GROUPS[a] + "_" + GROUPS[b]
            for j, k in enumerate(MEAS):
                q = {}
                for c in COHORTS:
                    x = cache[c, t]
                    v = x[:, a, j] - x[:, b, j]
                    q[c] = summary(v)
                    assert q[c]["valid"] == BOOTSTRAP_REPS
                    add(c, t, name, k, q[c])
                pooled = meta(q)
                assert pooled["k"] == 5 and pooled["scale"] >= 1
                add("pooled", t, name, k, pooled)
    assert len(rows) == (len(COHORTS) + 1) * len(MEAS) * (2 * len(CONTRASTS) - 1)
    pd.DataFrame(rows).to_csv(
        OUT / "tables" / "standardized_rates.csv", index=False, encoding="utf-8-sig"
    )
    summ = [w for d in qa.values() for w in d.values()]
    result = dict(
        cohorts=qa,
        rows=rows,
        groups=GROUPS,
        metrics=MEAS,
        model="8 midpoint steps at fixed origin f. Joint D,R likelihood. Separable h reused from identical household refits.",
        parameters="D, R, h. Each block has all intercepts as listed, five centered f terms (f-0.20)*4, then five centered age terms (age-70)/10. Point arrays stored separately. Bootstrap frequency vectors regenerated from the same seed and household order.",
        qa=dict(
            fits=len(summ),
            converged=sum(v["point_converged"] for v in summ),
            requested=sum(v["requested"] for v in summ),
            successful=sum(v["successful"] for v in summ),
            **{
                k: max(v[k] for v in summ)
                for k in (
                    "analytic_error",
                    "point_gradient",
                    "bootstrap_gradient",
                    "saved_h_gradient",
                    "row_error",
                    "archived_standardization_error",
                )
            },
        ),
    )
    dump(WORK / "standardized_fit.json", result)
    return serial(result)
