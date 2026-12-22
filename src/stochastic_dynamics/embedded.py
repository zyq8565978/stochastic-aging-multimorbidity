"""Integrated hazards and categorical f/age interactions with household resampling."""

import numpy as np
import pandas as pd
from src.harmonization.runtime_utils import COHORTS, N, seed
from src.stochastic_dynamics.ode_model import INITIAL, solve, precondition, exr, weights


def features(d, specification):
    vals = {"base": np.ones(len(d))}
    for c in COHORTS[1:]:
        if d.cohort.nunique() > 1:
            vals[c] = d.cohort.eq(c).to_numpy(float)
    vals["male"] = d.sex.eq(1).to_numpy(float)
    slopes = ["base"]
    if specification != "M0":
        vals.update(
            G1=d.group.eq(3), G2=d.group.ge(4), G3extra=d.group.eq(7), unknown=d.group.eq(-1)
        )
        if specification != "M1":
            slopes += ["G1", "G2", "G3extra", "unknown"]
    if specification not in ["M0", "M1", "M2"]:
        vals.update(edu1=d.edu.eq(1), edu2=d.edu.eq(2), edu_miss=d.edu.isna())
        slopes += ["edu1", "edu2", "edu_miss"]
    if specification in ["M3b", "M3c", "M3_MI", "M3_alt"]:
        vals.update(wealth1=d.wealth.eq(1), wealth2=d.wealth.eq(2), wealth_miss=d.wealth.isna())
        slopes += ["wealth1", "wealth2", "wealth_miss"]
    if specification == "int":
        vals.update(lowG1=(d.edu.eq(1) & d.group.eq(3)), lowG2=(d.edu.eq(1) & d.group.ge(4)))
        slopes += ["lowG1", "lowG2"]
    if "hbs" in d:
        vals["HBS"] = d.hbs.to_numpy()
        slopes += ["HBS"]
    x = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in vals.items()})
    # Never drop a row for a missing covariate. Sparse nuisance intercepts
    # are not estimated if supported by fewer than ten individuals.
    rare = []
    for k in list(x):
        if k.endswith("miss") or k == "unknown":
            u = x[k].eq(1).to_numpy()
            if d.loc[u, ["cohort", "pid"]].drop_duplicates().shape[0] < 10:
                rare.append(k)
                x.drop(columns=[k], inplace=True)
            elif np.sum(u & d.n10.gt(0).to_numpy()) < 10 and k in slopes:
                slopes.remove(k)
    # Resolve exact dependencies, e.g. if unknown status and education missing coincide.
    keep = []
    for k in x:
        if not keep or np.linalg.matrix_rank(gram(x[keep + [k]].to_numpy())) > len(keep):
            keep.append(k)
    x = x[keep]
    slopes = [k for k in slopes if k in keep]
    return x, slopes, rare


def gram(x):
    return x.T @ x


class Block:
    """One separable term. Use exact strata and tabulate only observed changes."""

    def __init__(self, d, kind, X, slopes):
        if kind == 0:
            a, b, e = d.n00, d.n01, np.zeros(len(d))
        elif kind == 1:
            a, b, e = d.n11, d.n10, np.zeros(len(d))
        else:
            a = d.surv & (~d.dead | d.exact)
            b = d.dead & ~d.exact & d.surv
            e = d.exact & d.surv
            deaths = X.to_numpy().T @ (d.surv & d.dead).to_numpy(float)
            labels = [k for k, n in zip(X.columns, deaths) if n >= 10]
            X = X[labels]
            slopes = [k for k in slopes if k in labels]
        self.labels = list(X)
        self.slopes = slopes
        self.kind = kind
        self.p = len(X.columns)
        self.q = len(slopes)
        self.initial = np.zeros(self.p + 2 * self.q)
        self.initial[[0, self.p, self.p + self.q]] = INITIAL[kind * 3 : kind * 3 + 3]
        ix = self.rows = np.flatnonzero(np.asarray(a, dtype=float) + np.asarray(b, dtype=float) > 0)
        self.a = np.asarray(a, dtype=float)[ix]
        self.change = np.flatnonzero(np.asarray(b)[ix])
        self.b = np.asarray(b, dtype=float)[ix][self.change]
        self.e = np.asarray(e, dtype=float)[ix]
        A = X.to_numpy()[ix].astype(np.int32)
        # HBS is the last column and can have five levels.
        assert "HBS" not in X or self.labels[-1] == "HBS"
        code = A @ (1 << np.arange(A.shape[1]))
        un, j, i = np.unique(code, return_index=True, return_inverse=True)
        self.i = i.ravel()
        self.Z = A[j].astype(float)
        self.V = self.Z[:, [self.labels.index(k) for k in slopes]]
        self.VT = self.V.copy()
        if "HBS" in slopes:
            self.VT[:, slopes.index("HBS")] = 0.0
        self.F = (d.f.to_numpy()[ix] - 0.2) * 4
        self.T = (d.age.to_numpy()[ix] - 70.0) / 10
        self.dt = d.dt.to_numpy()[ix]
        u, v = np.unique(self.dt, return_inverse=True)
        link, rev = np.unique(self.i * len(u) + v.ravel(), return_inverse=True)
        self.li = link // len(u)
        self.ld = u[link % len(u)] / 10
        self.rev = rev.ravel()

    def set(self, w):
        s = w[self.rows]
        self.y = self.a * s
        self.x = self.b * s[self.change]
        if self.kind == 2:
            self.event = self.e * s

    def __call__(self, b):
        p, q = self.p, self.q
        i = self.i
        c = self.Z @ b[:p]
        s = self.V @ b[p : p + q]
        t = self.VT @ b[p + q :]
        eta = c[i] + self.F * s[i] + self.T * t[i]
        r, dr = exr(self.ld * t[self.li])
        I = np.exp(eta + r[self.rev]) * self.dt
        obs = I[self.change]
        score = -self.y * I
        ll = score.sum() + self.x @ np.log(-np.expm1(-obs))
        score[self.change] += self.x * (obs / np.expm1(np.minimum(obs, 600)))
        tt = score * (dr * self.ld)[self.rev]
        if self.kind == 2:
            ll += self.event @ (eta + t[i] * (self.dt / 10))
            score += self.event
            tt += self.event * self.dt / 10
        g = np.concatenate(
            (
                self.Z.T @ np.bincount(i, score),
                self.V.T @ np.bincount(i, score * self.F),
                self.VT.T @ np.bincount(i, score * self.T + tt),
            )
        )
        return ll, g

    def transform(self, arr):
        # centered log intensities to raw intercepts and per-year/f slopes
        raw = np.zeros((len(arr), self.p, 3))
        raw[:, :, 0] = arr[:, : self.p]
        idx = [self.labels.index(k) for k in self.slopes]
        raw[:, idx, 1] = arr[:, self.p : self.p + self.q] * 4
        raw[:, idx, 2] = arr[:, self.p + self.q :] / 10
        raw[:, :, 0] -= 0.2 * raw[:, :, 1] + 70 * raw[:, :, 2]
        return raw


class Joint:
    def __init__(self, d, specification, penalty=0.0):
        self.penalty = penalty
        self.n = len(d)
        self.X, s, self.rare = features(d, specification)
        self.parts = [Block(d, h, self.X, s) for h in range(3)]
        self.idx = np.cumsum([0] + [len(x.initial) for x in self.parts])
        self.initial = np.concatenate([x.initial for x in self.parts])
        self.ridge = np.concatenate(
            [
                np.array(
                    [
                        0.0 if k in ["base", "HBS"] else penalty
                        for k in p.labels + p.slopes + p.slopes
                    ]
                )
                for p in self.parts
            ]
        )
        self.blocks = []
        for c in COHORTS:
            ix = np.flatnonzero(d.cohort.eq(c))
            if len(ix):
                self.blocks.append((seed(c), ix, d.cluster.to_numpy(int)[ix]))
        self.offset = d.wt.to_numpy(float) if "wt" in d else 1.0
        self.update(None)

    def update(self, k):
        w = np.ones(self.n) * self.offset
        for s, ix, cluster in self.blocks:
            if k is not None:
                w[ix] *= weights(s, k, int(cluster.max() + 1))[cluster]
            w[ix] *= self.n / len(self.blocks) / w[ix].sum()
        self.w = w
        for part in self.parts:
            part.set(w)

    def __call__(self, b):
        if np.max(abs(b)) > 60:
            return 1e10 + b @ b, 2 * b
        ll = 0.0
        g = np.empty_like(b)
        for j, part in enumerate(self.parts):
            sl = slice(self.idx[j], self.idx[j + 1])
            v, g[sl] = part(b[sl])
            ll += v
        return (-ll + 0.5 * self.ridge @ np.square(b)) / self.n, (-g + self.ridge * b) / self.n

    def inverse(self, b):
        H = np.zeros((len(b), len(b)))
        for j, part in enumerate(self.parts):
            sl = slice(self.idx[j], self.idx[j + 1])

            def f(x):
                y, g = part(x)
                return (-y + 0.5 * self.ridge[sl] @ np.square(x)) / self.n, (
                    -g + self.ridge[sl] * x
                ) / self.n

            H[sl, sl] = precondition(f, b[sl])
        return H


def optimize(d, specification, reps, tag=None, start=0, penalty=0.01):
    obj = Joint(d, specification, penalty)
    res, ok = solve(obj, obj.initial)
    if not ok:
        H = obj.inverse(obj.initial)
        res, ok = solve(obj, obj.initial, H)
    if not ok:
        raise ArithmeticError("point")
    # Refine marginal solutions using the observed block Hessian.
    if abs(res.jac).max() > 9e-7:
        update, good = solve(obj, res.x, obj.inverse(res.x))
        if good and abs(update.jac).max() < abs(res.jac).max():
            res = update
    arr = np.full((reps + 1, len(res.x)), np.nan)
    arr[0] = res.x
    H = obj.inverse(res.x)
    from scipy.optimize._numdiff import approx_derivative

    err = 0
    for j, p in enumerate(obj.parts):
        b = res.x[obj.idx[j] : obj.idx[j + 1]] + 0.002
        check = approx_derivative(lambda x: p(x)[0] / obj.n, b)
        err = max(err, float(np.max(abs(check - p(b)[1] / obj.n))))
    norms = []
    for i in range(reps):
        obj.update(i + start)
        r, ok = solve(obj, res.x, H, True)
        if ok:
            arr[i + 1] = r.x
            norms.append(np.max(np.abs(r.jac)))
        if tag and ((i + 1) % 100 == 0):
            print(tag, specification, "bootstrap", start + i + 1, flush=True)
    obj.update(None)
    # Only aggregate coefficients and summary metadata are eligible for checkpoints.
    anchors = dict(zip(obj.X.columns, np.average(obj.X, axis=0, weights=obj.w)))
    return dict(
        specification=specification,
        nuisance_ridge=penalty,
        gradient_error=err,
        est=arr,
        logLik=-res.fun * len(d),
        parameters=len(res.x),
        intervals=N(len(d)),
        people=N(d[["cohort", "pid"]].drop_duplicates().shape[0]),
        rate=(len(norms) / reps if reps else None),
        point_converged=True,
        gradient_max=np.max(abs(res.jac)),
        bootstrap_gradient_max=max(norms, default=None),
        requested=reps,
        successful=len(norms),
        rare_design=obj.rare,
        reference=anchors,
        blocks=[dict(labels=p.labels, slopes=p.slopes, p=p.p, q=p.q) for p in obj.parts],
    )
