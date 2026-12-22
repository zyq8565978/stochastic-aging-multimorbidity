from src.config import BOOTSTRAP_REPS


import numpy as np
import time
from src.harmonization.cohort_setup import CORE, masks, setup
from src.harmonization.runtime_utils import OUT, WORK, describe, dump, load, seed
from src.stochastic_dynamics.ode_engines import (
    precondition,
    solve_model,
    values,
    numerical,
    weights,
)
from .count_likelihood import call


def standardized(b):
    a = np.array(b).reshape(3, 3).copy()
    a[:, 0] += 0.2 * a[:, 1] + 70 * a[:, 2]
    a[:, 1] /= 4
    a[:, 2] *= 10
    return a.ravel()


def rnd(x, N):
    return np.floor(np.asarray(x) * N + 0.5).astype(int)


def predict(b, f, age, dt, on, N):
    xs = np.column_stack(((np.array(age) - 70) / 10, dt, on))
    X, ix = np.unique(xs, axis=0, return_inverse=True)
    P = call(standardized(b), np.ascontiguousarray(X), None, N, 8, True)
    p = P[ix.ravel(), rnd(f, N), : N + 1]
    return p / p.sum(1, keepdims=True)


def basis(x, n):
    ang = (np.arange(n) + 0.5) * (np.pi / n)
    xg = np.cos(ang)
    a, b = x.min(), x.max()
    r = (b - a) * 0.5
    if r == 0:
        return np.array([a]), np.ones((len(x), 1))
    w = np.sin(ang) * (-1) ** np.arange(n)
    d = (x[:, None] - a) / r - 1 - xg
    q = w / np.where(abs(d) > 1.0e-15, d, 1.0e-18)
    q /= q.sum(1, keepdims=True)
    return a + r * (1 + xg), q


class Fit:
    def __init__(self, d, N, grid=(18, 13), steps=8):
        self.n = len(d)
        self.N = N
        self.steps = steps
        self.grid = grid
        K = N + 1
        self.family = d.cluster.to_numpy(int)
        i = rnd(d.f, N)
        j = np.where(d.dead, K + d.exact.astype(int), rnd(d.end_f.fillna(0), N))
        self.ij = ij = i * (K + 2) + j
        assert np.all(i >= 0) & np.all(j >= 0) and (j <= K + 1).all()
        self.J = K * (K + 2)
        a = (d.age.to_numpy() - 70) / 10
        dt = d.dt.to_numpy()
        on = d.surv.to_numpy(float)
        assert (dt > 0).all() and np.all(on[d.dead])
        self.X = np.ascontiguousarray(np.column_stack([a, dt, on]))
        if grid:
            boxes = []
            rows = []
            for flag in np.unique(on):
                use = np.flatnonzero(on == flag)
                xa, va = basis(a[use], grid[0])
                xt, vt = basis(np.sqrt(dt[use]), grid[1])
                xt = xt**2
                q = np.array(np.meshgrid(xa, xt, [flag], indexing="ij")).reshape(3, -1).T.copy()
                boxes.append(q)
                rows.append((use, va, vt, len(q)))
            self.X = np.concatenate(boxes)
            self.rows = rows
            # log P has known |i-j| log(gap) singularity at zero, remove in interpolation.
            self.lg = np.log(dt) * np.where(j < K, abs(i - j), j == K)
            self.lk = np.log(self.X[:, 1])[:, None] * np.where(
                np.arange(self.J) % (K + 2) < K,
                abs(np.arange(self.J) // (K + 2) - np.arange(self.J) % (K + 2)),
                np.arange(self.J) % (K + 2) == K,
            )
        else:
            self.X, idx = np.unique(self.X, axis=0, return_inverse=True)
            self.idx = idx.ravel() * self.J + ij
        self.X = np.ascontiguousarray(self.X)
        self.set_weights(None)

    def set_weights(self, counts):
        w = counts[self.family] if counts is not None else np.ones(self.n)
        if not self.grid:
            self.z = np.bincount(self.idx, weights=w, minlength=len(self.X) * self.J) / self.n
            self.offset = 0.0
            return
        parts = []
        for use, a, b, q in self.rows:
            k = self.ij[use]
            # BLAS product of the two one-dimensional bases, grouped by start and endpoint.
            if not hasattr(self, "cache"):
                self.cache = {}
            if q not in self.cache:
                self.cache[q] = []
            if id(use) not in self.cache:
                order = k.argsort()
                unique, start = np.unique(k[order], return_index=True)
                self.cache[id(use)] = (
                    use[order],
                    a[order].T.copy(),
                    b[order],
                    list(zip(unique, start, np.r_[start[1:], len(use)])),
                )
            r, av, bv, spans = self.cache[id(use)]
            out = np.zeros((self.J, q))
            bb = bv * w[r, None]
            for h, l, u in spans:
                out[h] = (av[:, l:u] @ bb[l:u]).ravel()
            parts.append(out.T)
        self.z = np.ascontiguousarray(np.concatenate(parts)) / self.n
        self.offset = np.sum(self.z * self.lk) - self.lg @ w / self.n

    def __call__(self, b):
        v, g = call(b, self.X, self.z, self.N, self.steps)
        return v + self.offset, g


def initial(c, g):
    with np.load(OUT / "draws" / f"{c}_ode.npz") as f:
        return standardized(f[g][0])


def newfit(obj, x, H=None, criterion=4.0e-8):
    # BFGS with a monotone safeguard, no reliance on absolute changes at roundoff.
    x = x.copy()
    v, g = obj(x)
    P = np.eye(9) if H is None else H.copy()
    for j in range(110):
        if max(abs(g)) < criterion:
            return x, v, max(abs(g))
        dx = -(P @ g)
        if max(abs(dx)) > 1:
            dx /= max(abs(dx))
        for t in range(20):
            l, h = obj(x + dx)
            if l <= v + 1.0e-4 * (g @ dx) + 2.0e-12:
                break
            dx *= 0.5
        else:
            break
        y = h - g
        q = y @ dx
        if q > 1.0e-24:
            a = P @ y
            P += np.outer(dx, dx) * ((q + y @ a) / q**2) - (np.outer(dx, a) + np.outer(a, dx)) / q
        else:
            P = np.eye(9)
        x += dx
        v = l
        g = h
    res, ok = solve_model(obj, x, precondition(obj, x), True)
    if not ok:
        raise ArithmeticError("master fit")
    return res.x, res.fun, max(abs(res.jac))


def precise(d, N, b, ns=8, H=None, minimum=0):
    direct = Fit(d, N, None, ns)
    for l, grid in enumerate([(20, 24), (26, 30), (34, 38), (43, 52), None]):
        if l < minimum:
            continue
        if not grid or len(direct.X) < np.prod(grid) * d.surv.nunique():
            grid = None
        obj = Fit(d, N, grid, ns)
        b, L, gr = newfit(obj, b, H, 8.0e-9)
        value, G = direct(b)
        err = max(abs(G - obj(b)[1]))
        if grid and (err > 5.0e-9 or abs(value - L) > 1e-9):
            continue
        e = numerical(obj, b)
        qa = dict(
            describe(d),
            steps=ns,
            grid=grid,
            analytic_error=e,
            gradient=gr,
            logLik=-len(d) * value,
            exact_grad=max(abs(G)),
            kernel_ll_gap=abs(value - L),
            kernel_grad_gap=err,
            parameter=values(b)[:9],
            delta_f=4 * (b[1] - b[4]),
        )
        assert max(e, max(abs(G))) < 1.0e-7
        return obj, b, qa, l
    raise ArithmeticError("direct")


def train_only(c, d, N, g):
    # Entire training fit is independent of fitted values from test households.
    init = load(OUT / "dynamics.json")["cohorts"][c]["train"]["ode"][g]
    return precise(d[~d.test & masks(d, True)[g]], N, standardized(init))[2]


def workgroup(c, d, n, N, g):
    ts = time.time()
    u = d[masks(d)[g]]
    full = u["complete_zero"] & (u["complete_one"] | u.dead)
    obj, b, q, l = precise(u, N, initial(c, g))
    H = precondition(obj, b)
    train = train_only(c, d, N, g)
    _, _, complete, _ = precise(u[full], N, b, H=H)
    _, _, fine, _ = precise(u, N, b, 16, H=H)
    from src.stochastic_dynamics import tagged

    res = dict(
        point=q,
        train=train,
        complete=complete,
        step16=fine,
        step_gap=abs(q["delta_f"] - fine["delta_f"]),
        partial_intervals=Nsafe((~full).sum()),
        tag=tagged.check(q["parameter"], N),
    )
    print(c, g, "point", round(q["delta_f"], 4), q["grid"], round(time.time() - ts, 1), flush=True)
    dump(WORK / f"{c}_{g}_param.json", res)
    B = min(200, BOOTSTRAP_REPS)
    out = np.full((B + 1, 9), np.nan)
    out[0] = values(b)[:9]
    if obj.grid:
        direct = Fit(u, N, None)
    errors = []
    grads = []
    refined = 0
    for i in range(B):
        w = weights(seed(c), i, n)
        obj.set_weights(w)
        try:
            x, v, gr = newfit(obj, b, H)
        except ArithmeticError:
            x, v, gr = newfit(obj, b)
        # Recheck score on original observation times every 50th draw and for distant proposals.
        if obj.grid and (i % 50 == 0 or i == B - 1 or np.max(abs(x - b)) > 0.4):
            direct.set_weights(w)
            ge = max(abs(direct(x)[1]))
            if ge > 9.8e-8:
                refined += 1
                x, v, gr = newfit(direct, x, H)
                ge = gr
            errors.append(ge)
        grads.append(gr)
        out[i + 1] = values(x)[:9]
    out, verification = exact_refits(c, u, n, N, out)
    res["bootstrap"] = dict(
        exact_check=verification,
        **dict(
            requested=B,
            successful=len(grads),
            rate=len(grads) / B,
            max_grad=max(grads),
            checked_direct=len(errors) if errors else B,
            direct_refined=refined,
            max_direct_gradient=max(errors) if errors else max(grads),
        ),
    )
    assert np.all(np.isfinite(out))
    print(c, g, "done", round(time.time() - ts, 1), flush=True)
    np.save(WORK / f"{c}_{g}_matrix.npy", out)
    dump(WORK / f"{c}_{g}_result.json", res)
    return out, res


from src.harmonization.panel_builder import N as Nsafe


def run(c, resume=False, only=None):
    d, v, I, Y, death, o = setup(c)
    n = int(v.cluster.max() + 1)
    d["complete_zero"] = o.n[d.index] == len(I)
    d["complete_one"] = np.roll(o.n, -1)[d.index] == len(I)
    assert np.all(d.dead | np.isfinite(d.end_f))
    out = {}
    r = {}
    for g in ["overall"] + CORE:
        if only is not None and g not in only:
            continue
        if resume and (WORK / f"{c}_{g}_result.json").exists():
            out[g] = np.load(WORK / f"{c}_{g}_matrix.npy")
            r[g] = load(WORK / f"{c}_{g}_result.json")
        else:
            out[g], r[g] = workgroup(c, d, n, len(I), g)
    if only is None:
        np.savez_compressed(OUT / "draws" / f"{c}_master.npz", **out)
        dump(WORK / f"{c}_master.json", r)


def exact_refits(c, d, n, N, draws):
    """Refine approximate bootstrap fits on exact age and time support."""
    objective = Fit(d, N, None)
    original_max = final_max = change = 0.0
    refined = 0
    H = None
    for k, coefficients in enumerate(draws[1:]):
        objective.set_weights(weights(seed(c), k, n))
        x = standardized(coefficients)
        score = max(abs(objective(x)[1]))
        original_max = max(original_max, score)
        if score >= 8.0e-8:
            if H is None:
                H = precondition(objective, x)
            x, _, score = newfit(objective, x, H, 2.0e-8)
            updated = values(x)[:9]
            change = max(change, max(abs(coefficients - updated)))
            coefficients[:] = updated
            refined += 1
        final_max = max(final_max, score)
    assert final_max < 1.0e-7
    return draws, dict(
        exact_draws=len(draws) - 1,
        exact_gradient=final_max,
        initial_gradient=original_max,
        extra_refits=refined,
        max_change=change,
    )
