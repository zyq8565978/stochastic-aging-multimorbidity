"""Illness history conserving panel likelihood and restricted functional years.
Only population-level model parameters are checkpointed. Durations are actual;
age and functional burden use four prespecified bins each in panel likelihood.
"""

from src.config import BOOTSTRAP_REPS
import numpy as np
import pandas as pd
from src.harmonization.runtime_utils import N, OUT, WORK, dump, load, rate, seed, serial
from src.stochastic_dynamics.ode_model import weights, precondition
from scipy.optimize import minimize
from scipy.optimize._numdiff import approx_derivative
from scipy.stats import t as student
from scipy.linalg import expm
from scipy.special import gammaln
from src.stochastic_dynamics.meta_synthesis import summary, synth

DRAWS = OUT / "draws"
NAMES = ["S0_clean", "S0_iso", "P1_cross", "G1", "PP_2+", "PC_2+", "G3_2+", "Dead"]
CORE = [0, 3, 4, 5, 6]
LOW = {"P0_both": "S0_iso", "PP_1": "P1_cross", "PC_1": "P1_cross", "P1_both": "P1_cross"}


def codes(s):
    return pd.Categorical(s.replace(LOW), categories=NAMES).codes.astype(int)


# Positive/negative mental or cognitive screens can switch in either direction.
# Transition to the high disease-history layer cannot be undone.
EDGES = [
    [(0, 1), (0, 2), (3, 4), (3, 5), (4, 6), (5, 6)],
    [(1, 0), (2, 0), (4, 3), (5, 3), (6, 4), (6, 5)],
    [(1, 2), (0, 3), (2, 4), (2, 5)],
    [(j, 7) for j in range(7)],
]
I, J = np.array(sum(EDGES, [])).T
KIND = np.concatenate([np.full(len(x), j) for j, x in enumerate(EDGES)])
NE = len(I)
# One intercept per allowed edge and common effects within each class of rate.
A, F = np.meshgrid([-1.5, -0.5, 0.5, 1.5], [-0.8, -0.4, 0.4, 1.4], indexing="ij")
X = np.column_stack([A.ravel(), F.ravel()])


def strata(age, f):
    return np.searchsorted([60, 70, 80], age, side="right") * 4 + np.digitize(f, [1.0e-9, 0.2, 0.4])


def generator(b):
    b = np.atleast_2d(b)
    logs = b[:, None, :NE] + (X @ b[:, NE:].reshape(-1, 4, 2).transpose(0, 2, 1))[:, :, KIND]
    rates = np.exp(logs)
    q = np.zeros((len(b), 16, 8, 8))
    q[:, :, I, J] = rates
    q[:, :, range(8), range(8)] = -q.sum(axis=-1)
    return q


def polynomial(q, t):
    # Uniformization evaluates exp(t Q) by stochastic matrix powers.
    # The Poisson truncation bound is below 2e-17 at the largest time.
    r = max(0.5, -q.diagonal(axis1=-1, axis2=-2).min())
    L = float(r * np.max(t))
    if L > 200:
        raise FloatingPointError()
    end = int(np.ceil(L + 10 * np.sqrt(L) + 21))
    while (end + 1) * np.log(L) - L - gammaln(end + 2) - np.log1p(-L / (end + 2)) > -39:
        end += 1
    B = np.eye(8) + q / r
    powers = np.empty((end + 1, *q.shape))
    powers[0] = np.eye(8)
    powers[1] = B
    for i in range(2, end + 1):
        np.matmul(powers[i - 1], B, out=powers[i])
    h = np.arange(end + 1)
    tt = (t * r)[:, None]
    W = np.exp(np.log(tt) * h - tt - gammaln(h + 1))
    P = (W @ powers.reshape(end + 1, -1)).reshape(len(t), *q.shape)
    return P, (B, r, powers, W)


def pull(grad, cache):
    # Reverse differentiation through the matrix power recurrence.
    # r can be held constant because uniformization is invariant to its choice.
    B, r, powers, W = cache
    v = (W.T @ grad.reshape(len(W), -1)).reshape(powers.shape)
    adj = v[-1]
    A = np.zeros_like(B)
    for i in range(len(v) - 2, -1, -1):
        A += powers[i].swapaxes(-2, -1) @ adj
        if i:
            adj = v[i] + adj @ B.swapaxes(-2, -1)
    return A / r


class Panel:
    def __init__(self, d, train=False):
        tag = "_train" if train else ""
        s = d.loc[~d.test] if train else d
        i = codes(s["state" + tag])
        j = codes(s["next_state" + tag])
        dead = s.dead.to_numpy()
        known = s.surv.to_numpy()
        exact = s.exact.to_numpy() & dead
        j[dead] = 7
        assert not np.any((i >= 3) & (j >= 0) & (j < 3))
        keep = (i >= 0) & ((j >= 0) | known)
        i = i[keep]
        j = j[keep]
        exact = exact[keep]
        known = known[keep]
        s = s.loc[keep]
        assert not ((j == 7) & ~known).any()
        t, td = np.unique(np.round(s.dt.to_numpy(), 10), return_inverse=True)
        assert np.min(t) > 0
        self.t = t
        self.n = len(i)
        self.cl = s.cluster.to_numpy(int)
        key = (td * 16 + strata(s.age.to_numpy(), s.f.to_numpy())) * 8 + i
        self.full = key * 8 + np.maximum(j, 0)
        self.ncell = len(t) * 16 * 8
        self.reg = (j >= 0) & ~exact
        self.regix = self.full[self.reg]
        self.ex = exact
        self.exix = key[self.ex]
        self.cond = (j < 0) | (~known)
        self.cix = key[self.cond]
        self.csign = np.where(known[self.cond], 1.0, -1.0)
        self.audit = dict(
            intervals=N(self.n),
            people=N(s.pid.nunique()),
            exact_deaths=N(np.sum(exact)),
            interval_deaths=N(np.sum((j == 7) & ~exact)),
            conditional_on_survival=N(np.sum(~known)),
            unknown_live_endpoint=N(np.sum(j < 0)),
        )
        self.set_weights(None)

    def set_weights(self, w):
        f = np.ones(self.n) if w is None else w[self.cl]
        n = self.ncell
        self.obs = np.bincount(self.regix, f[self.reg], minlength=n * 8).reshape(-1, 16, 8, 8)
        self.e = np.bincount(self.exix, f[self.ex], minlength=n).reshape(-1, 16, 8)
        self.s = np.bincount(self.cix, f[self.cond] * self.csign, minlength=n).reshape(-1, 16, 8)

    def __call__(self, b):
        q = generator(b)[0]
        try:
            P, cache = polynomial(q, self.t)
        except (FloatingPointError, OverflowError):
            return 1e8 + b @ b, 2 * b
        # Death known by month contributes its density P_alive(t) q_to_death.
        # Unclassified survivors contribute their row survival probability.
        # Beyond mortality ascertainment condition on survival.
        h = q[:, :, 7, None]
        dens = np.maximum((P @ h)[..., 0], 1.0e-250)
        live = np.maximum(1 - P[..., 7], 1.0e-250)
        lp = np.maximum(P, 1.0e-250)
        g = self.obs / lp
        ll = (
            (self.obs * np.log(lp)).sum()
            + (self.e * np.log(dens)).sum()
            + (self.s * np.log(live)).sum()
        )
        g[..., 7] -= self.s / live
        de = self.e / dens
        g += de[..., None] * h.swapaxes(-1, -2)
        A = pull(g, cache)
        A[:, :, 7] += np.einsum("tki,tkij->kj", de, P)
        eta = (A[:, I, J] - A[:, I, I]) * q[:, I, J]
        slopes = eta.T @ X
        r = np.zeros((4, 2))
        np.add.at(r, KIND, slopes)
        return -ll / self.n, -np.r_[eta.sum(axis=0), r.ravel()] / self.n


def optimize(obj, x, H=None, boot=False):
    opts = dict(gtol=4.0e-8 if boot else 8.0e-10, maxiter=850)
    if H is not None:
        opts["hess_inv0"] = H
    out = minimize(obj, x, method="BFGS", jac=True, options=opts)
    if np.max(abs(out.jac)) >= 9.0e-8 and H is not None:
        return optimize(obj, x, None, boot)
    if not np.isfinite(out.fun) or np.max(abs(out.jac)) >= 1.0e-7:
        raise ArithmeticError("BFGS")
    return out


def point(obj):
    x = np.r_[
        np.log(
            np.array(
                [
                    0.08,
                    0.05,
                    0.09,
                    0.04,
                    0.07,
                    0.1,
                    0.3,
                    0.25,
                    0.23,
                    0.2,
                    0.2,
                    0.18,
                    0.07,
                    0.09,
                    0.09,
                    0.05,
                    0.007,
                    0.012,
                    0.017,
                    0.016,
                    0.02,
                    0.027,
                    0.035,
                ]
            )
        ),
        [0.15, 0.1, -0.15, -0.1, 0.2, 0.1, 0.7, 0.55],
    ]
    res = optimize(obj, x)
    b = res.x + np.linspace(-0.025, 0.025, len(x))
    err = max(abs(approx_derivative(lambda z: obj(z)[0], b) - obj(b)[1]))
    assert err < 1.0e-7
    q = generator(res.x)[0]
    P, _ = polynomial(q, obj.t)
    diff = max(
        np.max(abs(P[i] - np.array([expm(a * obj.t[i]) for a in q])))
        for i in [0, len(obj.t) // 2, -1]
    )
    hist = float(np.abs(P[:, :, 3:7, :3]).max())
    mass = float(np.max(abs(P.sum(-1) - 1)))
    assert diff < 1e-10 and hist == 0 and mass < 1.0e-10
    qa = dict(
        **obj.audit,
        point_converged=True,
        gradient_error=float(err),
        gradient_max=float(max(abs(res.jac))),
        logLik=-res.fun * obj.n,
        expm_error=float(diff),
        mass_error=mass,
        history_error=hist,
    )
    return res, qa


def calibration(c, d, v, death, b, h):
    from src.stochastic_dynamics.calibration_validation import survival_pairs

    t = survival_pairs(c, d, v, death, h)
    old = d.loc[t.index]
    assert old.test.all() and old.surv.all()
    i = codes(old.state_train)
    j = np.where(t.dead, 7, codes(v.state_train)[t.target.to_numpy()])
    assert not np.any((i >= 3) & (j >= 0) & (j < 3))
    cov = strata(old.age.to_numpy(), old.f.to_numpy())
    steps, ix = np.unique(t.plan, return_inverse=True)
    P, cache = polynomial(generator(b)[0], steps)
    pred = P[ix, cov, i]
    use = (i >= 0) & (j >= 0)
    assert np.min(pred[use]) >= 0 and np.max(abs(pred[use].sum(1) - 1)) < 1.0e-9
    counts = np.eye(8)[j]

    def group(s):
        p = old.loc[s]
        Np = p.pid.nunique()
        Nf = p.cluster.nunique()
        audit = dict(people=N(Np), households=N(Nf), intervals=N(len(p)))
        if min(Np, Nf) < 10:
            return audit
        a = counts[s].mean(0)
        m = pred[s].mean(0)
        freq = counts[s].sum(0).astype(int)
        obs = {
            k: (float(a[jj]) if min(freq[jj], len(p) - freq[jj]) >= 10 else "<10")
            for jj, k in enumerate(NAMES)
        }
        return dict(
            **audit,
            tv=float(0.5 * np.abs(m - a).sum()),
            observed=obs,
            predicted=dict(zip(NAMES, m)),
            brier=float(np.mean(np.sum((pred[s] - counts[s]) ** 2, axis=1))),
        )

    overall = group(use)
    active = i >= 0
    exact = t.dead.to_numpy()[active].sum()
    return dict(
        **overall,
        eligible=bool(
            old.loc[use, "pid"].nunique() >= 200
            and old.loc[use, "cluster"].nunique() >= 100
            and overall["tv"] <= 0.10
        ),
        nominal_years=h,
        plans=steps,
        by_origin={NAMES[k]: group(use & (i == k)) for k in range(7)},
        observed_death_all_verified=rate(exact, active.sum()),
        predicted_death_all_verified=np.mean(pred[active, 7]),
        unclassified_endpoint=N((active & ~use).sum()),
    )


def fit(c):
    from src.harmonization.cohort_setup import setup

    d, v, it, Y, death, o = setup(c)
    nf = int(v.cluster.max() + 1)
    obj = Panel(d)
    res, qa = point(obj)
    train, check = point(Panel(d, True))
    tests = {h: calibration(c, d, v, death, train.x, h) for h in [2, 4]}
    beta = np.empty(((BOOTSTRAP_REPS + 1), len(res.x)))
    beta[0] = res.x
    norms = []
    # A full refit for each family resample. The curvature affects start only.
    H = precondition(obj, res.x)
    for i in range(BOOTSTRAP_REPS):
        obj.set_weights(weights(seed(c), i, nf))
        r = optimize(obj, res.x, H, True)
        norms.append(max(abs(r.jac)))
        beta[i + 1] = r.x
    qa.update(
        requested=BOOTSTRAP_REPS,
        successful=len(norms),
        rate=len(norms) / BOOTSTRAP_REPS,
        bootstrap_gradient_max=max(norms),
    )
    q = generator(beta)
    assert np.max(abs(q[:, :, 3:7, :3])) == 0.0
    assert np.max(abs(q.sum(3))) < 1.0e-8
    assert np.max(abs(q[:, :, 7])) == 0.0
    keys = [f"{NAMES[i]}_to_{NAMES[j]}" for i, j in zip(I, J)] + [
        name + "_" + x
        for name in ["positive", "negative", "illness", "death"]
        for x in ["age_band", "f_band"]
    ]
    md = dict(
        names=NAMES,
        coefficients={k: summary(beta[:, i]) for i, k in enumerate(keys)},
        qa=qa,
        train_qa=check,
        holdout=tests,
        eligible=all(t["eligible"] for t in tests.values()),
        max_forbidden_rate=0.0,
        coding="P0_both joins S0_iso. PP_1, PC_1 and P1_both join P1_cross.",
        design="log rate, 23 allowed edges, age and f slopes shared within four rate classes. Age cuts 60/70/80, scores -1.5/-.5/.5/1.5; f=0, (0,.20), [.20,.40), >=.40, scores -.8/-.4/.4/1.4. Aggregate interviews with identical duration in strata. No penalties.",
    )
    np.savez_compressed(DRAWS / f"{c}_panel.npz", beta=beta, train=train.x, columns=np.array(keys))
    dump(WORK / f"{c}_panel.json", md)
    print(
        c,
        "panel complete",
        qa["gradient_max"],
        qa["gradient_error"],
        [(h, round(t["tv"], 4)) for h, t in tests.items()],
        flush=True,
    )
    return md


from src.stochastic_dynamics.survival_projection import Chain

DT = 0.25
SCENARIOS = {
    "D080": (0.8, 1.0),
    "R125": (1.0, 1.25),
    "D120": (1 / 1.20, 1.0),
    "R120": (1.0, 1.20),
    "D101": (1 / 1.01, 1.0),
    "R101": (1.0, 1.01),
}
WINDOWS = ["55_65", "65_75", "75_85"]
HORIZONS = ["55_85", "55_70", "65_75"]
ENDPOINTS = ["LE", "Below", "Above"]
PAIRS = [(3, 0), (4, 0), (5, 0), (6, 0), (4, 3), (5, 3), (6, 3), (4, 5)]


def initialprob(c, d, n, m, age):
    u = d.loc[(d.age >= age) & (d.age < age + 5) & d.state.ne("Unknown")].drop_duplicates("pid")
    ix = u.cluster.to_numpy(int)
    assert u.pid.nunique() >= 10
    a = np.clip(m * u.f.to_numpy(), 0, m)
    j = a.astype(int)
    x = a - j
    P = np.empty(((BOOTSTRAP_REPS + 1), m + 1))
    for i in range((BOOTSTRAP_REPS + 1)):
        w = np.ones(len(u)) if i == 0 else weights(seed(c), i - 1, n)[ix]
        p = np.bincount(j, w * (1.0 - x), minlength=m + 1) + np.bincount(
            np.minimum(m, j + 1), w * x, minlength=m + 1
        )
        P[i] = p / p.sum()
    return P, dict(people=N(len(u)), avg_f=float(P[0] @ np.arange(m + 1) / m))


def hold_kernel(beta, m, dt):
    # Uniformization of exp(Q*dt) for all draws. Never renormalize a forbidden edge.
    q = generator(beta)
    P, cache = polynomial(q, np.array([dt]))
    P = P[0]
    mass = np.max(abs(P.sum(-1) - 1))
    assert mass < 1.0e-11 and np.max(abs(P[:, :, 3:7, :3])) == 0 and P.min() >= 0
    bins = strata(50, np.arange(m + 1) / m)
    P = P.reshape(len(beta), 4, 4, 8, 8)
    return np.ascontiguousarray(P[:, :, bins, :7, :7]), mass


def mapped_rates(chain, D, R, dx, rx, dfac, rfac):
    # 8 midpoint exponential maps per quarter for the time-inhomogeneous process.
    # Pass -log(1-p)/dt to Chain so that its binomial convolution uses p exactly.
    d = D * (dfac * DT / 8)
    r = R * (rfac * DT / 8)
    p = 0.0
    q = 0.0
    for k in range(8):
        lam = d + r
        anymove = -np.expm1(-lam)
        p = p + anymove * (d / lam - p)
        q = q + anymove * (r / lam - q)
        d = d * dx
        r = r * rx
    return chain.kernel(
        -np.log1p(-np.minimum(p, 1.0 - 1.0e-15)) / DT, -np.log1p(-np.minimum(q, 1.0 - 1.0e-15)) / DT
    )


def project_chunk(panel, ode, starts, m):
    # Backward recursion over observed disease-history and integer deficit count.
    # A cycle advances health history with competing mortality, then functionality
    # at the resulting living state. Death has no future reward; it is never applied twice.
    chain = Chain(m)
    b = len(panel)
    P, eps = hold_kernel(panel, m, DT)
    r = ode.reshape(-1, 2, 3)
    scale = DT / 8
    d0, r0 = np.exp(r[:, :, 0, None] + r[:, :, 1, None] * chain.f).transpose(1, 0, 2)
    dx, rx = np.exp(scale * r[:, :, 2, None]).transpose(1, 0, 2)
    rw = np.column_stack([chain.f < 0.2, chain.f >= 0.2]) * DT / 2
    # Carry one pair of continuation rewards per horizon and perturbation.
    values = np.zeros((b, 7, m + 1, 2 * (3 + 3 * len(SCENARIOS))))
    ans = {}
    for tick in range(119, -1, -1):
        age = 55 + DT * tick
        block = tick // 40
        k = 6 + block * 2 * len(SCENARIOS)
        if tick % 40 == 39:
            values[..., k : k + 2 * len(SCENARIOS)] = np.tile(values[..., :2], len(SCENARIOS))
        D = d0 * np.exp((age + 0.5 * scale) * r[:, 0, 2, None])
        R = r0 * np.exp((age + 0.5 * scale) * r[:, 1, 2, None])
        T = P[:, int(strata(age, 0)) // 4]

        def step(v, dfac=1.0, rfac=1.0):
            K = mapped_rates(chain, D, R, dx, rx, dfac, rfac).reshape(b, 7, m + 1, m + 1)
            u = K @ (v + np.tile(rw, v.shape[-1] // 2))
            return (T @ u.swapaxes(1, 2)).swapaxes(1, 2) + np.tile(rw, v.shape[-1] // 2)

        end = k + 2 * len(SCENARIOS)
        a = np.r_[0, 1, 2, 3, 4, 5, np.arange(end, values.shape[-1])]
        # Do not propagate after the target end for a restricted reward.
        if age >= 70:
            a = a[(a != 2) & (a != 3)]
        if age >= 75 or age < 65:
            a = a[(a != 4) & (a != 5)]
        values[..., a] = step(values[..., a])
        for j, (df, rf) in enumerate(SCENARIOS.values()):
            col = k + 2 * j
            values[..., col : col + 2] = step(values[..., col : col + 2], df, rf)
        if tick == 40:
            ans["65_75"] = np.einsum("bf,bgfr->bgr", starts[65], values[..., 4:6])
        if tick == 0:
            ans["55_85"] = np.einsum("bf,bgfr->bgr", starts[55], values[..., :2])
            ans["55_70"] = np.einsum("bf,bgfr->bgr", starts[55], values[..., 2:4])
            lever = np.einsum("bf,bgfr->bgr", starts[55], values[..., 6::2]).reshape(
                b, 7, 3, len(SCENARIOS)
            )
    out = np.stack([ans[k] for k in HORIZONS], axis=1)
    yrs = np.concatenate([out.sum(-1, keepdims=True), out], axis=-1)
    assert np.all(yrs >= 0) and np.all(
        yrs[:, :, :, 0] <= np.array([30.0, 15.0, 10.0])[None, :, None] + 1.0e-8
    )
    assert np.all(np.isfinite(lever))
    return yrs, lever, eps


def run(c):
    from src.harmonization.cohort_setup import setup

    pri = load(WORK / f"{c}_panel.json")
    d, v, I4, *_ = setup(c)
    m = len(I4)
    n = int(v.cluster.max() + 1)
    beta = np.load(DRAWS / f"{c}_panel.npz")["beta"]
    with np.load(DRAWS / f"{c}_ode.npz") as z:
        a = np.stack([z[k][:, :6] for k in NAMES[:7]], axis=1)
    assert a.shape == ((BOOTSTRAP_REPS + 1), 7, 6) and np.isfinite(a).all()
    starts = {}
    init = {}
    for age in [55, 65]:
        starts[age], init[age] = initialprob(c, d, n, m, age)
    chunks = []
    for i in range(0, (BOOTSTRAP_REPS + 1), 42):
        ix = slice(i, i + 42)
        chunks.append(project_chunk(beta[ix], a[ix], {k: p[ix] for k, p in starts.items()}, m))
    yrs = np.concatenate([x[0] for x in chunks])
    L = np.concatenate([x[1] for x in chunks])
    mass = max(x[2] for x in chunks)
    err = float(np.max(abs(yrs[..., 0] - yrs[..., 1] - yrs[..., 2])))
    assert err < 1.0e-11
    forward_error = verify_propagation(beta[0], a[0], m, starts, yrs, L)
    np.savez_compressed(
        DRAWS / f"{c}_health.npz",
        years=yrs,
        perturbed_below=L,
        states=np.array(NAMES[:7]),
        horizons=np.array(HORIZONS),
        metrics=np.array(ENDPOINTS),
        windows=np.array(WINDOWS),
        scenarios=np.array(list(SCENARIOS)),
    )
    years = {}
    year_diff = {}
    lever = {}
    for i, h in enumerate(HORIZONS):
        years[h] = {
            NAMES[g]: {key: summary(yrs[:, i, g, k]) for k, key in enumerate(ENDPOINTS)}
            for g in range(7)
        }
        year_diff[h] = {
            NAMES[g] + "_" + NAMES[u]: {
                key: summary(yrs[:, i, g, k] - yrs[:, i, u, k]) for k, key in enumerate(ENDPOINTS)
            }
            for g, u in PAIRS
        }
    for j, t in enumerate(WINDOWS):
        lever[t] = {}
        for g in range(7):
            base = yrs[:, 0, g, 1]
            delta = {k: L[:, g, j, u] - base for u, k in enumerate(SCENARIOS)}
            delta["net125"] = delta["R125"] - delta["D080"]
            delta["net120"] = delta["R120"] - delta["D120"]
            delta["net101"] = delta["R101"] - delta["D101"]
            delta["elastic_R"] = np.log1p(delta["R101"] / base) / np.log(1.01)
            delta["elastic_D"] = -np.log1p(delta["D101"] / base) / np.log(1.01)
            lever[t][NAMES[g]] = {k: summary(x) for k, x in delta.items()}
    pri.update(
        years=years,
        year_diff=year_diff,
        lever=lever,
        initial=init,
        transport=dict(
            forward_check=forward_error,
            mass_error=mass,
            max_forbidden_probability=0.0,
            additivity_error=err,
            successful=BOOTSTRAP_REPS,
            requested=BOOTSTRAP_REPS,
            rate=1.0,
            step=DT,
            substeps=8,
            note="Joint household refits of panel, ODE and starting f. Starting f common across groups, first eligible origin aged a to <a+5. P0_both uses S0_iso dynamics. ODE after the illness-state update. Panel only for death. Interventions occur in 10-year windows on the same 55 to 85 horizon.",
        ),
    )
    dump(WORK / f"{c}_dynamic.json", pri)
    print(c, "dynamic complete", float(err), flush=True)
    return serial(pri)


def combine_common(data):
    # Weight all additive components by the REML weights of the primary
    # restricted years below threshold. A nonoptimal but common fixed weight
    # requires variance=sum(w_i^2 * (v_i+tau^2)) and trace correction to Q.
    # For the primary endpoint this reduces exactly to standard modified HK.
    keys = list(data)
    k = len(keys)
    if k < 2:
        return {}
    out = {}
    groups = "Below" in data[keys[0]]
    anchor = None
    if groups:
        y = np.array([data[c]["Below"]["estimate"] for c in keys])
        v = np.array([data[c]["Below"]["se"] for c in keys]) ** 2
        anchor = 1.0 / (v + synth(y, v)["REML"]["tau2"])
        anchor /= anchor.sum()
    for what in data[keys[0]]:
        x = [data[c][what] for c in keys]
        y = np.array([s["estimate"] for s in x])
        v = np.array([s["se"] for s in x]) ** 2
        assert np.min(v) > 0
        sd = synth(y, v)
        ref = sd["REML"]
        vr = v + ref["tau2"]
        w = anchor if groups else (1 / vr) / (1 / vr).sum()
        mu = w @ y
        scale = (w @ np.square(y - mu)) / ((w * (1.0 - w)) @ vr)
        pre = np.square(w) @ vr
        se = np.sqrt(max(1.0, scale) * pre)
        cut = student.ppf(0.975, k - 1)
        p = 2.0 * student.sf(abs(mu) / se, k - 1)
        m = dict(
            estimate=mu,
            se=se,
            p=p,
            k=k,
            ci95=[mu - cut * se, mu + cut * se],
            I2=ref["I2"],
            Q=ref["Q"],
            tau2=ref["tau2"],
            prediction=None,
            scale=scale,
            used_scale=max(1.0, scale),
            weights=dict(zip(keys, w)),
            HKSJ=ref,
            DL=sd["DL"],
        )
        if k >= 3:
            span = student.ppf(0.975, k - 2) * np.sqrt(ref["tau2"] + se**2)
            m["prediction"] = [mu - span, mu + span]
        if groups:
            err = np.sqrt(scale * pre)
            m["HKSJ_shared"] = dict(
                estimate=mu,
                se=err,
                ci95=[mu - cut * err, mu + cut * err],
                p=2 * student.sf(abs(mu) / err, k - 1) if err else None,
            )
        if what == "Below" or not groups:
            assert abs(mu - ref["estimate"]) < 1.0e-10 and abs(scale - ref["scale"]) < 1.0e-7
        out[what] = m
    return out


def pool(results, eligible):
    if isinstance(eligible, dict):
        eligible = {k for k, v in eligible.items() if v}
    accepted = [c for c, s in results.items() if c in eligible and s["eligible"]]

    def collect(which):
        out = dict(years={}, year_diff={}, lever={})
        if len(which) < 2:
            return out
        err = 0.0
        for section in list(out):
            for horizon, groups in results[which[0]][section].items():
                row = out[section][horizon] = {}
                for g in groups:
                    t = combine_common({c: results[c][section][horizon][g] for c in which})
                    if section != "lever":
                        err = max(
                            err,
                            abs(
                                t["LE"]["estimate"]
                                - t["Below"]["estimate"]
                                - t["Above"]["estimate"]
                            ),
                        )
                    row[g] = t
        assert err < 1.0e-10
        out["additivity_error"] = err
        return out

    all_set = collect(list(results))
    return serial(
        dict(
            primary=all_set if len(accepted) == len(results) else collect(accepted),
            all=all_set,
            included=accepted,
            method="Common normalized weights w for each group or contrast, based on REML for Below. Endpoint-specific V_i=v_i+tau2_REML. SE^2 = sum(w_i^2 V_i) times max(1,sum[w_i(y_i-mu)^2]/sum[w_i(1-w_i)V_i]). Individual default HKSJ and DL alongside; PI uses t(k-2).",
        )
    )


def tables(results, pooled):
    import csv

    base = OUT / "tables"
    ans = {}

    def csvout(name, rows):
        with (base / name).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            w.writeheader()
            w.writerows(rows)
        ans[name] = len(rows)

    def stats(a):
        obj = dict(
            estimate=a["estimate"],
            se=a["se"],
            p=a["p"],
            valid=a.get("valid"),
            k=a.get("k"),
            I2=a.get("I2"),
            tau2=a.get("tau2"),
        )
        obj["lo"], obj["hi"] = a["ci95"] or [None, None]
        obj["PI_lo"], obj["PI_hi"] = a.get("prediction") or [None, None]
        for tag in ["HKSJ", "DL", "HKSJ_shared"]:
            if tag not in a:
                continue
            r = a[tag]
            obj[tag + "_estimate"] = r["estimate"]
            obj[tag + "_p"] = r["p"]
            obj[tag + "_lo"], obj[tag + "_hi"] = r["ci95"]
        for c, v in a.get("weights", {}).items():
            obj["w_" + c] = v
        return obj

    rows = []
    for c, r in results.items():
        for h, x in r["holdout"].items():
            for origin, ss in {"all": x, **x["by_origin"]}.items():
                if "predicted" not in ss:
                    continue
                for target in NAMES:
                    rows.append(
                        dict(
                            cohort=c,
                            window=h,
                            origin=origin,
                            destination=target,
                            people=ss["people"],
                            households=ss["households"],
                            intervals=ss["intervals"],
                            observed=ss["observed"][target],
                            predicted=ss["predicted"][target],
                            TV=ss["tv"],
                            brier=ss["brier"],
                            window_pass=x["eligible"],
                        )
                    )
    csvout("panel_holdout.csv", rows)
    years = []
    lever = []
    for c, r in list(results.items()) + [
        ("REML_mHK_primary", pooled["primary"]),
        ("REML_mHK_all", pooled["all"]),
    ]:
        for section in ["years", "year_diff", "lever"]:
            for horizon, groups in r[section].items():
                for g, z in groups.items():
                    for what, x in z.items():
                        row = dict(
                            cohort=c,
                            section=section,
                            ages=horizon,
                            group=g,
                            metric=what,
                            **stats(x),
                        )
                        if section == "lever":
                            row["followup"] = "55_85"
                            row["unit"] = (
                                "log_elasticity"
                                if what.startswith("elastic")
                                else "below_years_difference"
                            )
                            lever.append(row)
                        else:
                            years.append(row)
    csvout("dynamic_years.csv", years)
    csvout("dynamic_levers.csv", lever)
    return ans


def verify_propagation(panel, ode, m, starts, Y, W):
    """Independent forward integration, direct 2-state maps, Bernoulli convolution."""
    q = generator(panel)[0]
    F = np.arange(m + 1) / m
    lookup = np.stack([expm(v * 0.25) for v in q])[:, :7, :7]
    maxdiff = 0.0
    for start, stop, loc, w, k in [
        (55, 85, 0, None, None),
        (55, 70, 1, None, None),
        (65, 75, 2, None, None),
        (55, 85, 0, 2, 0),
        (55, 85, 0, 1, 1),
        (55, 85, 0, 0, 2),
    ]:
        g = 4
        S = np.zeros((7, m + 1))
        S[g] = starts[start][0]
        tot = []
        for tick in range((stop - start) * 4 + 1):
            tot.append([S.sum(), S[:, F < 0.2].sum(), S[:, F >= 0.2].sum()])
            if tick == (stop - start) * 4:
                break
            a = start + tick / 4
            factor = (
                list(SCENARIOS.values())[k] if k is not None and (a - 55) // 10 == w else (1.0, 1.0)
            )
            T = lookup[strata(a, F)]
            moved = np.einsum("if,fij->jf", S, T)
            P = np.broadcast_to([0, 1], (7, m + 1, 2))
            b = ode.reshape(7, 2, 3)
            for i in range(8):
                lam = np.exp(
                    b[:, :, 0, None]
                    + b[:, :, 1, None] * F
                    + b[:, :, 2, None] * (a + (i + 0.5) / 32)
                )
                d, r = (lam * np.array(factor)[None, :, None]).transpose(1, 0, 2)
                zq = np.exp(-(d + r) / 32)
                P = zq[:, :, None] * P + (((1.0 - zq) * d) / (d + r))[:, :, None]
            mat = np.zeros((7, m + 1, m + 1))
            mat[:, :, 0] = 1.0
            for i in range(m):
                u = np.where((np.arange(m + 1) > i)[None, :], P[:, :, 1], P[:, :, 0])[:, :, None]
                mat = mat * (1.0 - u) + np.roll(mat, 1, axis=2) * u
            S = (moved[:, None, :] @ mat)[:, 0, :]
            assert abs(S.sum() - moved.sum()) < 1.0e-10
        pred = np.trapezoid(tot, dx=0.25, axis=0)
        maxdiff = max(
            maxdiff,
            float(max(abs(pred - Y[0, loc, g])))
            if k is None
            else float(abs(pred[1] - W[0, g, w, k])),
        )
    assert maxdiff < 1.0e-9
    return maxdiff
