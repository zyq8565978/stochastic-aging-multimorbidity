"""Check trained panel and the final coupled quarterly map together."""

from src.harmonization.runtime_utils import COHORTS, OUT, WORK, N, load, dump, serial, seed
from src.harmonization.cohort_setup import setup
from src.stochastic_dynamics.calibration_validation import survival_pairs, agebin, AGES
from src.stochastic_dynamics.dynamics_estimation import (
    NAMES,
    CORE,
    codes,
    generator,
    strata,
    hold_kernel,
    mapped_rates,
    DT,
)
from src.stochastic_dynamics.survival_projection import Chain
from scipy.linalg import expm
import numpy as np
import csv


MAP = {"S0_iso": "G0", "P1_cross": "G2"}
LM = NAMES[:7]
assert list(CORE) == [0, 3, 4, 5, 6] and NAMES[1:3] == list(MAP) and DT == 0.25


def trained(c):
    z = load(OUT / "dynamics.json")
    rec = z["cohorts"][c]
    ode = rec["train"]["ode"]
    assert set(LM) - set(ode) == set(MAP)
    with np.load(OUT / "draws" / f"{c}_panel.npz", allow_pickle=False) as data:
        b = data["train"].copy()
    a = np.array([ode[MAP.get(g, g)][:6] for g in LM], float)
    assert np.all(np.isfinite(a)) and b.shape == (31,) and np.all(np.isfinite(b))
    return a.reshape(7, 2, 3), b, rec["validation"]["split"], z["dynamic"][c]["holdout"]


def months(x):
    assert np.isfinite(x).all() and np.max(abs(x * 12.0 - np.rint(x * 12.0))) < 1.0e-7
    return np.rint(x * 12.0).astype(int)


class Forward:
    """Transition and functional kernels indexed by age month. Exact 1/2 month final step when needed."""

    def __init__(self, m, ode, b, first, last):
        self.chain = chain = Chain(m)
        self.m = m
        self.ode = ode
        self.Q = generator(b)[0]
        self.T = {}
        self.K = {}
        self.first = first
        self.error = {
            "transition_mass": 0.0,
            "forbidden": 0.0,
            "reference_ode_kernel": 0.0,
            "reference_panel_kernel": 0.0,
            "adjoint_check": 0.0,
            "probability_bounds": 0.0,
            "proxy_risk_high": 0.0,
        }
        f = chain.f
        self.f = f
        for step in [1, 2, 3]:
            a = hold_kernel(b[None, :], m, step / 12)[0][0]
            self.T[step] = a
            # T indexed by age band, number of deficits, current living state, next living state.
            T = np.stack([expm(q * step / 12) for q in self.Q])
            self.check("transition_mass", T.sum(2) - 1.0)
            self.check("forbidden", T[:, 3:7, :3])
            zz = T[strata(np.array([50, 60, 70, 80])[:, None], f[None, :]), :7, :7]
            self.check("reference_panel_kernel", a - zz)
            self.K[step] = np.concatenate(
                [
                    self.kernel(np.arange(i, min(last + 1, i + 80)) / 12, step)
                    for i in range(first, last + 1, 80)
                ]
            )

    def check(self, k, x):
        self.error[k] = max(self.error[k], float(np.max(abs(x))))

    def kernel(self, ages, step):
        dt = step / 12
        scale = dt / 8
        r = self.ode
        a = ages[:, None, None, None] + 0.5 * scale
        v = np.exp(
            r[None, :, :, 0, None] + r[None, :, :, 1, None] * self.f + r[None, :, :, 2, None] * a
        )
        D, R = v[:, :, 0, :], v[:, :, 1, :]
        dx, rx = np.exp(r[:, :, 2, None] * scale).transpose(1, 0, 2)
        d = D * scale
        u = R * scale
        p = q = 0.0
        for t in range(8):
            s = d + u
            h = -np.expm1(-s)
            p = p + h * (d / s - p)
            q = q + h * (u / s - q)
            d = d * dx
            u = u * rx
        # Chain converts intensities back to probabilities using its fixed DT.
        conv = lambda z: -np.log1p(-np.minimum(z.reshape(-1, self.m + 1), 1.0 - 1.0e-15)) / DT
        K = self.chain.kernel(conv(p), conv(q)).reshape(len(ages), 7, self.m + 1, self.m + 1)
        if step == 3:
            ref = mapped_rates(
                self.chain,
                D.reshape(-1, self.m + 1),
                R.reshape(-1, self.m + 1),
                np.broadcast_to(dx, D.shape).reshape(-1, self.m + 1),
                np.broadcast_to(rx, R.shape).reshape(-1, self.m + 1),
                1.0,
                1.0,
            )
            self.check("reference_ode_kernel", K - ref.reshape(K.shape))
        self.check("transition_mass", K.sum(-1) - 1.0)
        return K

    def interval(self, ages0, duration):
        # Backward representation of forward propagation. No simulated individuals.
        # Components = alive; alive*f; alive*(f>=.2); any proxy state at a propagation boundary.
        n = len(ages0)
        m = self.m
        C = np.zeros((n, 7, m + 1, 4))
        C[..., 0] = 1.0
        C[..., 1] = self.f
        C[..., 2] = self.f >= 0.2
        C[:, 1:3, :, 3] = 1.0
        times = list(range(0, duration, 3))
        for start in reversed(times):
            step = min(3, duration - start)
            age = ages0 + start
            K = self.K[step][age - self.first]
            T = self.T[step][np.searchsorted([720, 840, 960], age, side="right")]
            # Starting state advances under the panel. The destination-specific kernel updates FI.
            C = (T @ (K @ C).swapaxes(1, 2)).swapaxes(1, 2)
            C[:, 1:3, :, 3] = 1.0
        self.check("proxy_risk_high", C[:, 3:, :, 3])
        self.check("probability_bounds", np.minimum(np.minimum(C, 1.0 - C), 0.0))
        # Independent direct forward update on an artificial state distribution for each schedule.
        v = np.ones((7, m + 1))
        v /= v.size
        never = v.copy()
        never[1:3] = 0.0
        hit = v[1:3].sum()
        expected = np.einsum("sm,smj->j", v, C[0])
        for start in times:
            step = min(3, duration - start)
            age = ages0[0] + start
            kk = self.K[step][age - self.first]
            tt = self.T[step][np.searchsorted([720, 840, 960], age, side="right")]
            V = np.einsum("sim,mij->sjm", np.stack((v, never)), tt)
            hit += V[1, 1:3].sum()
            V[1, 1:3] = 0.0
            v, never = np.einsum("sjm,jmn->sjn", V, kk)
        self.check(
            "adjoint_check",
            np.array([v.sum(), np.sum(v * self.f), np.sum(v[:, self.f >= 0.2]), hit]) - expected,
        )
        return C

    def predict(self, age, dt, index, f):
        q = months(dt)
        months0 = months(age)
        out = np.empty((len(age), 4))
        assert np.all(q > 0) and np.all(index >= 0) and np.all(index < 7)
        for length in np.unique(q):
            take = q == length
            ages, inverse = np.unique(months0[take], return_inverse=True)
            C = self.interval(ages, int(length))
            init = f[take] * self.m
            j = np.floor(init).astype(int)
            w = (init - j)[:, None]
            out[take] = (1 - w) * C[inverse, index[take], j] + w * C[
                inverse, index[take], np.minimum(self.m, j + 1)
            ]
        assert np.all(np.isfinite(out)) and np.all(out[:, 0] > 0.0)
        return out


def outcomes(t, d, v, o):
    old = d.loc[t.index]
    assert old.test.all() and old.surv.all()
    ix = codes(old.state_train)
    end = t.target.to_numpy()
    active = ix >= 0
    j = np.where(t.dead.to_numpy(), 7, codes(v.state_train)[end])
    assert not np.any((ix >= 3) & (j >= 0) & (j < 3))
    x = old.loc[active, ["pid", "cluster", "age", "f"]].copy()
    x["i"] = ix[active]
    x["j"] = j[active]
    x["dead"] = t.dead.to_numpy()[active]
    x["plan"] = t.plan.to_numpy()[active]
    x["agebin"] = agebin(x.age)
    x["outcome"] = np.where((end >= 0) & o.valid[end], o.f[end], np.nan)[active]
    assert x.loc[x.dead, "outcome"].isna().all()
    return x


def score(x):
    def safe(a):
        return min(a.pid.nunique(), a.cluster.nunique()) >= 10

    if not safe(x):
        from src.config import InputError

        raise InputError(
            "Insufficient held-out households for one or more prespecified starting states."
        )
    r = dict(
        people=N(x.pid.nunique()),
        households=N(x.cluster.nunique()),
        intervals=N(len(x)),
        observed_death=float(x.dead.mean()) if safe(x[x.dead]) and safe(x[~x.dead]) else "<10",
        predicted_death=float(1.0 - x.alive.mean()),
        proxy_touch_probability=float(x.touch.mean()),
    )
    r["death_bias"] = (
        r["predicted_death"] - r["observed_death"]
        if isinstance(r["observed_death"], float)
        else None
    )
    f = x.loc[x.outcome.notna()]
    r["function_people"] = N(f.pid.nunique())
    r["function_intervals"] = N(len(f))
    for label, source in [("mean", "mean_pred"), ("tail", "tail_pred")]:
        rows = []
        cells = []
        for k, g in f.groupby("agebin"):
            if not safe(g):
                continue
            if label == "tail":
                event = g.outcome >= 0.2
                if not (safe(g[event]) and safe(g[~event])):
                    continue
            else:
                if not safe(g[g.outcome > 0.0]):
                    continue
                event = g.outcome
            cells.append(AGES[k])
            rows.append([g.pid.nunique(), event.mean(), g[source].mean()])
        r[label + "_age_bands"] = ";".join(cells)
        if not rows:
            for item in ["rmse", "observed", "predicted"]:
                r[label + "_" + item] = None
        else:
            w, obs, pr = np.array(rows).T
            r[label + "_rmse"] = float(np.sqrt(np.average((obs - pr) ** 2, weights=w)))
            r[label + "_observed"] = float(np.average(obs, weights=w))
            r[label + "_predicted"] = float(np.average(pr, weights=w))
    return r


def run(c):
    assert c in COHORTS
    a, b, s, old = trained(c)
    d, v, I, Y, death, o = setup(c)
    n = int(v.cluster.max() + 1)
    expected = np.random.default_rng(s["seed"]).permutation(n)[: s["test_households"]]
    assert s["seed"] == seed(c) + 4117 and np.array_equal(
        v.test.to_numpy(), v.cluster.isin(expected).to_numpy()
    )
    assert s["test_households"] + s["train_households"] == n
    frames = {h: outcomes(survival_pairs(c, d, v, death, h), d, v, o) for h in [2, 4]}
    amin = min(months(x.age.to_numpy()).min() for x in frames.values())
    amax = max(months((x.age + x.plan).to_numpy()).max() for x in frames.values())
    model = Forward(len(I), a, b, amin, amax)
    result = {}
    for h, x in frames.items():
        f = model.predict(x.age.to_numpy(), x.plan.to_numpy(), x.i.to_numpy(), x.f.to_numpy())
        x["alive"] = f[:, 0]
        x["mean_pred"] = f[:, 1] / f[:, 0]
        x["tail_pred"] = f[:, 2] / f[:, 0]
        x["touch"] = f[:, 3]
        t = old[str(h)]
        out = result[str(h)] = {}
        for idx in [-1, *CORE]:
            start = "all" if idx == -1 else NAMES[idx]
            eligible = x if idx == -1 else x.loc[x.i == idx]
            both = eligible.loc[eligible.j >= 0]
            row = score(both)
            ver = score(eligible)
            reference = t if idx == -1 else t["by_origin"][start]
            assert all(row[k] == reference[k] for k in ["people", "households", "intervals"])
            base_d = reference["observed"]["Dead"]
            if isinstance(base_d, (int, float)):
                assert abs(base_d - both.dead.mean()) < 1.0e-12
            if idx == -1:
                assert abs(ver["observed_death"] - t["observed_death_all_verified"]) < 1.0e-12
            exact = idx >= 3
            assert (row["proxy_touch_probability"] == 0.0) == exact
            row.update({("verified_" + key): val for key, val in ver.items()})
            row.update(
                exact_transport=exact,
                ODE_source="trained_exact" if exact else "trained_proxy_G0_G2",
                panel_death=reference["predicted"]["Dead"],
                panel_TV=reference["tv"],
            )
            out[start] = row
    assert max(model.error.values()) < 1.0e-10
    assert model.error["forbidden"] == 0.0 and model.error["proxy_risk_high"] == 0.0
    data = dict(
        coupled=result,
        checks=model.error,
        split_verified=True,
        trained_fields_only=True,
        unavailable=list(MAP),
        substitution=MAP,
    )
    dump(WORK / f"{c}_hold.json", data)
    print(c, "Projections checked", flush=True)
    return serial(data)


def collect():
    data = {c: load(WORK / f"{c}_hold.json") for c in COHORTS}
    with (OUT / "tables" / "panel_holdout.csv").open("r", encoding="utf-8-sig", newline="") as f:
        panel = list(csv.DictReader(f))
    origins = {}
    rows = []
    for old in panel:
        r = dict(record_type="panel", **old)
        r["cohort_window_pass"] = r.pop("window_pass")
        r["state_TV_le_010"] = float(r["TV"]) <= 0.10 if r["origin"] != "all" else None
        id = (r["cohort"], r["window"], r["origin"])
        origins.setdefault(id, set()).add(r["destination"])
        rows.append(r)
    # Small, suppressed non-primary groups may have no panel row.
    expected = {
        (c, str(h), g) for c in COHORTS for h in (2, 4) for g in ("all", *[NAMES[k] for k in CORE])
    }
    if not expected.issubset(origins):
        from src.config import InputError

        raise InputError(
            "Missing primary states in the household holdout. Check cohort eligibility."
        )
    assert len(panel) == len(origins) * len(NAMES) and all(
        x == set(NAMES) for x in origins.values()
    )
    coupled = []
    for c, q in data.items():
        for h, items in q["coupled"].items():
            assert set(items) == {"all", *[NAMES[k] for k in CORE]}
            for g, t in items.items():
                coupled.append(dict(record_type="coupled", cohort=c, window=h, origin=g, **t))
    assert len(coupled) == len(expected)
    rows.extend(coupled)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    dest = OUT / "tables" / "coupled_holdout_check.csv"
    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with dest.open("r", encoding="utf-8-sig", newline="") as f:
        proof = list(csv.DictReader(f))
    assert len(proof) == len(coupled) + len(panel) and "window_pass" not in fields
    for r, p in zip(panel, proof):
        assert all(p["cohort_window_pass" if k == "window_pass" else k] == v for k, v in r.items())
    check = {k: max(s["checks"][k] for s in data.values()) for k in data[COHORTS[0]]["checks"]}
    info = dict(
        cohorts=data,
        rows=coupled,
        checks=check,
        panel_rows=len(panel),
        coupled_rows=len(coupled),
        state_TV_over_010=sum(
            r["state_TV_le_010"] is False for r in rows if r.get("destination") == "Dead"
        ),
        original_rows_preserved=True,
        exact_rows=sum(r["exact_transport"] for r in coupled),
        source="Reuse fitted training parameters and household splits. For states without separate estimates, use the prespecified proxy group.",
        forecast="Predict by planned follow-up months. Evolve disease history and competing mortality before destination-specific functional updates. Eight midpoint substeps per quarter.",
        target="Mortality among classified starting and terminal states or confirmed deaths. Additional verified analysis includes living endpoints without classes. Functional calibration requires 80% coverage.",
        flags="Window eligibility is cohort-wide. Total variation threshold is state-specific. Both apply to panel rows only.",
    )
    dump(WORK / "hold.json", info)
    return serial(info)
