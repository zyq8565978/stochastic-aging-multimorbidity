"""Marginal likelihood of an entire participant trajectory, shared Gauss-Hermite node.
The mortality factor has no random effect. Its MLE and paired household draws
are exactly the primary estimates, verified against the unmodified objective.
"""

from src.config import BOOTSTRAP_REPS


import numpy as np
import time
from src.harmonization.runtime_utils import N, OUT, WORK, dump, load, seed
from src.harmonization.cohort_setup import setup, masks
from .ode_model import weights
from src.stochastic_dynamics.ode_engines import (
    Engine,
    ode_map,
    numerical,
    precondition,
    solve_model,
)
from src.stochastic_dynamics.ode_model import raw, exr
from functools import lru_cache


@lru_cache(None)
def gh(k):
    z, w = np.polynomial.hermite.hermgauss(k)
    return z * np.sqrt(2), w / np.sqrt(np.pi)


def nodes(b, f, age, dt, k=7):
    z, w = gh(k)
    f, age, dt = np.broadcast_arrays(
        *[np.atleast_1d(x).astype(float).ravel() for x in [f, age, dt]]
    )
    ld = b[0] + f * b[1] + age * b[2] + z[:, None] * b[9]
    lr = b[3] + f * b[4] + age * b[5] - z[:, None] * b[9] * b[10]
    p, q = ode_map(ld, lr, b[2] * 10, b[5] * 10, dt)[:2]
    return p, q, w


def encode(b):
    z = np.array(b[:9]).reshape(3, 3)
    return np.column_stack(
        (z[:, 0] + 0.2 * z[:, 1] + 70 * z[:, 2], z[:, 1] / 4, z[:, 2] * 10)
    ).ravel()


def decode(x, h, fixed):
    sig = abs(x[6])
    gamma = 1.0 if fixed else (x[7] / x[6] if x[6] else np.nan)
    return np.r_[raw(x[:3]), raw(x[3:6]), h, sig, gamma]


class Trajectory:
    def __init__(self, s):
        self.n = len(s)
        self.people = s.pid.nunique()
        visit = s.loc[~s.dead]
        assert visit.pid.is_monotonic_increasing
        self.sep = np.r_[0, np.flatnonzero(np.diff(visit.pid)) + 1, len(visit)].astype("i")
        self.fam = visit.cluster.to_numpy(int)[self.sep[:-1]]
        self.freq = np.ones(len(self.fam))
        _, idx, j = np.unique(
            np.rec.fromarrays([visit.f.to_numpy(), visit.age.to_numpy(), visit.dt.to_numpy()]),
            return_index=True,
            return_inverse=True,
        )
        self.X = np.ascontiguousarray(
            np.column_stack(
                (
                    (visit.f.to_numpy()[idx] - 0.2) * 4,
                    (visit.age.to_numpy()[idx] - 70) / 10,
                    visit.dt.to_numpy()[idx],
                )
            ),
            dtype="d",
        )
        self.counts = np.ascontiguousarray(
            np.column_stack((j.ravel(), visit.n00, visit.n01, visit.n11, visit.n10)), dtype="i"
        )
        self.surv = Engine(s, "ode")
        self.k = 7

    def set_weights(self, freq):
        self.freq = np.ones(len(self.fam)) if freq is None else freq[self.fam].astype("d")

    def __call__(self, x):
        if np.max(abs(x)) > 45:
            return 1e10 + x @ x, 2 * x
        b = np.r_[x, x[-1]] if len(x) == 7 else x
        z, w = gh(self.k)
        y = mixed_loglik(b, z, np.log(w), self.X, self.counts, self.sep, self.freq)
        if not np.isfinite(y).all():
            return 1.0e10 + x @ x, 2 * x
        if len(x) == 7:
            y[7] += y[8]
            y = y[:-1]
        return -y[0] / self.n, -y[1:] / self.n

    def mortality(self, h):
        alpha, beta, t = encode(np.r_[np.zeros(6), h])[6:]
        obj = self.surv
        a, e, j = obj.z[4:]
        eta = alpha + beta * obj.F + t * obj.A
        logI = exr(obj.d * (t / 10))[0]
        I = np.exp(eta + logI) * obj.d
        return j @ np.log(-np.expm1(-I)) - a @ I + e @ (eta + t * (obj.d / 10))

    def loglike(self, b, k=7):
        self.k = k
        self.set_weights(None)
        x = np.r_[encode(b)[:6], b[9], b[9] * b[10]]
        loss, grad = self(x)
        return -self.n * loss + self.mortality(b[6:9])

    def zero_check(self, b):
        z = self.loglike(np.r_[b[:9], 0.0, 1.0])
        return abs(z / self.n + self.surv(encode(b))[0])


@lru_cache(None)
def old():
    return load(OUT / "dynamics.json")["cohorts"]


def ref(c, name):
    with np.load(OUT / "draws" / (c + "_ode.npz")) as d:
        a = d[name][: MIXED_REPS + 1]
    assert a.shape == (MIXED_REPS + 1, 9) and np.isfinite(a).all()
    return a, np.array(old()[c]["train"]["ode"][name], float)


def optimize(f, x, H=None):
    fit, ok = solve_model(f, x, H, True)
    if not ok:
        fit, ok = solve_model(f, fit.x, None, True)
    return fit, ok


def point(f, init, mort, fixed, k=7, H=None):
    f.set_weights(None)
    f.k = k
    fit, ok = optimize(f, init, H)
    if not ok:
        raise ArithmeticError("Mixed model did not converge")
    x = fit.x
    err = numerical(f, x)
    assert err < 1.0e-7
    b = decode(x, mort, fixed)
    assert np.isfinite(b).all() and b[9] > 0.0
    qa = dict(
        converged=ok,
        gradient_error=err,
        gradient_max=float(np.max(abs(fit.jac))),
        logLik=f.loglike(b, k),
    )
    return b, x, qa


def compare(f, refb, b, kpars):
    test = f.zero_check(refb)
    assert test < 1.0e-9
    model = f.loglike(b)
    normal = -f.n * f.surv(encode(refb))[0]

    def bic(ll, k):
        return -2 * ll + k * np.log(f.people)

    return dict(
        people=N(f.people),
        intervals=N(f.n),
        baseline_logLik=normal,
        logLik=model,
        baseline_BIC=bic(normal, 9),
        BIC=bic(model, kpars),
        difference_BIC=bic(model, kpars) - bic(normal, 9),
        difference_person_loss=(normal - model) / f.people,
        zero_effect_error=test,
    )


def block(c, g, d, n):
    a, t = ref(c, g)
    f = Trajectory(d.loc[masks(d)[g]])
    m = masks(d, True)[g]
    tr = Trajectory(d.loc[m & ~d.test])
    te = Trajectory(d.loc[m & d.test])
    out = {}
    draws = {}
    # Initialize the free fit from the preceding constrained optimum.
    xt = x = None
    for fixed in (True, False):
        start = time.time()
        tag = "fixed" if fixed else "free"
        if fixed:
            ini_train = np.r_[encode(t)[:6], 0.6]
            ini_all = np.r_[encode(a[0])[:6], 0.6]
        else:
            assert xt is not None and x is not None
            ini_train = np.r_[xt, xt[-1]]
            ini_all = np.r_[x, x[-1]]
        train, xt, trainqa = point(tr, ini_train, t[6:], fixed)
        scores = dict(
            train=compare(tr, t, train, 10 if fixed else 11),
            test=compare(te, t, train, 10 if fixed else 11),
        )
        full, x, fullqa = point(f, ini_all, a[0, 6:], fixed)
        H = precondition(f, x)
        check, _, qa11 = point(f, x, a[0, 6:], fixed, 11, H)
        qa11.update(
            delta_f_change=(check[1] - check[4]) - (full[1] - full[4]),
            sigma_change=check[9] - full[9],
            gamma_change=check[10] - full[10],
            max_parameter_change=np.max(abs(check - full)),
            parameter=check,
            mean_ll_change_at_seven=(f.loglike(full, 11) - fullqa["logLik"]) / f.n,
        )
        f.k = 7
        draws[g + "__" + tag] = arr = np.full((MIXED_REPS + 1, 11), np.nan)
        arr[0] = full
        grad = []
        print(c, g, tag, "point complete", round(time.time() - start, 1), flush=True)
        for j in range(MIXED_REPS):
            f.set_weights(weights(seed(c), j, n))
            fit, ok = optimize(f, x, H)
            if not ok:
                fit, ok = optimize(f, ini_all)
            if ok:
                b = decode(fit.x, a[j + 1, 6:], fixed)
                if np.isfinite(b).all() and b[9] > 0:
                    arr[j + 1] = b
                    grad.append(float(np.max(abs(fit.jac))))
        f.set_weights(None)
        qa = dict(
            requested=MIXED_REPS,
            successful=len(grad),
            rate=len(grad) / MIXED_REPS,
            bootstrap_gradient_max=max(grad, default=None),
            point=fullqa,
            eleven=qa11,
            train=trainqa,
            gradient_error=max(q["gradient_error"] for q in [fullqa, trainqa, qa11]),
            gradient_max=max(q["gradient_max"] for q in [fullqa, trainqa, qa11]),
        )
        out[tag] = dict(train=train, full=full, qa=qa, scores=scores)
        print(
            c, g, tag, "bootstrap complete", qa["rate"], round(time.time() - start, 1), flush=True
        )
    return out, draws


def run(c):
    d, v, *_ = setup(c)
    n = int(v.cluster.max() + 1)
    records = {}
    archive = {}
    for g in ["overall", "S0_clean"]:
        records[g], a = block(c, g, d, n)
        archive.update(a)
        np.savez_compressed(OUT / "draws" / f"{c}_mixed.npz", **archive)
        dump(WORK / f"{c}_mixed.json", records)
    return verify(c, records, d)


def verify(c, records=None, d=None):
    # Cross-check held-out joint likelihood against a separate NumPy sum over people.
    from scipy.special import logsumexp

    dest = WORK / f"{c}_mixed.json"
    if records is None:
        records = load(dest)
    if d is None:
        d = setup(c)[0]
    for g, variants in records.items():
        s = d.loc[d.test & masks(d, True)[g]]
        f = Trajectory(s)
        starts = np.r_[0, np.flatnonzero(np.diff(s.pid)) + 1]
        for result in variants.values():
            b = result["train"]
            p, q, w = nodes(b, s.f, s.age, s.dt)
            ll = (
                np.log1p(-p) * s.n00.to_numpy()
                + np.log(p) * s.n01.to_numpy()
                + np.log1p(-q) * s.n11.to_numpy()
                + np.log(q) * s.n10.to_numpy()
            )
            by = np.add.reduceat(ll, starts, axis=1)
            target = logsumexp(by + np.log(w[:, None]), axis=0).sum() + f.mortality(b[6:9])
            err = abs(target - result["scores"]["test"]["logLik"]) / len(s)
            assert err < 1.0e-9
            result["qa"]["heldout_likelihood_error"] = err
    dump(dest, records)
    return records


MIXED_REPS = min(BOOTSTRAP_REPS, 100)


def mixed_loglik(b, z, lw, design, counts, sep, freq):
    """Gauss-Hermite trajectory likelihood, with one shared node per person.

    The first six scores are common log-rate intercepts and slopes. The last
    two scores differentiate the opposite-signed node loadings. Frequencies
    always weight whole trajectories after marginalization.
    """
    from scipy.special import logsumexp

    burden, age, gap = design.T
    index, n00, n01, n11, n10 = counts.T
    people = sep[:-1]
    logp = np.empty((len(freq), len(z)))
    scores = np.empty((len(freq), len(z), 6))
    for j, node in enumerate(z):
        step = gap * 0.125
        d = np.exp(b[0] + burden * b[1] + (age + step * 0.05) * b[2]) * step * np.exp(node * b[6])
        r = np.exp(b[3] + burden * b[4] + (age + step * 0.05) * b[5]) * step * np.exp(-node * b[7])
        di = np.exp(step * 0.1 * b[2])
        ri = np.exp(step * 0.1 * b[5])
        p = q = pu = pv = qu = qv = pa = pb = qa = qb = 0.0
        for i in range(8):
            t = (i + 0.5) * step * 0.1
            x = d + r
            e = np.exp(-x)
            short = x < 1.0e-5
            f = np.where(short, -np.expm1(-x), 1.0 - e) / x
            df = np.where(short, -0.5 + x * (1.0 / 3.0 - 0.125 * x), (e - f) / x)
            u = d * df - e * p
            v = r * df - e * q
            ap, bp = d * (u + f), r * u
            aq, bq = d * v, r * (v + f)
            pu, pv = pu * e + ap, pv * e + bp
            qu, qv = qu * e + aq, qv * e + bq
            pa, pb = pa * e + ap * t, pb * e + bp * t
            qa, qb = qa * e + aq * t, qb * e + bq * t
            p, q = p * e + d * f, q * e + r * f
            d *= di
            r *= ri
        p = np.where(p >= 1.0, 1.0 - 1.0e-15, p)[index]
        q = np.where(q >= 1.0, 1.0 - 1.0e-15, q)[index]
        contributions = n00 * np.log1p(-p) + n01 * np.log(p) + n11 * np.log1p(-q) + n10 * np.log(q)
        logp[:, j] = lw[j] + np.add.reduceat(contributions, people)
        left = (n01 - (n00 + n01) * p) / (p * (1.0 - p))
        right = (n10 - (n11 + n10) * q) / (q * (1.0 - q))
        onset = pu[index] * left + qu[index] * right
        repair = pv[index] * left + qv[index] * right
        a = age[index]
        f = burden[index]
        block = (
            onset,
            f * onset,
            a * onset + pa[index] * left + qa[index] * right,
            repair,
            f * repair,
            a * repair + pb[index] * left + qb[index] * right,
        )
        for col, score in enumerate(block):
            scores[:, j, col] = np.add.reduceat(score, people)
    marginal = logsumexp(logp, axis=1)
    masses = freq[:, None] * np.exp(logp - marginal[:, None])
    answer = np.empty(9)
    answer[0] = freq @ marginal
    answer[1:7] = np.einsum("ij,ijk->k", masses, scores)
    answer[7] = np.sum(masses * z * scores[:, :, 0])
    answer[8] = -np.sum(masses * z * scores[:, :, 3])
    return answer
