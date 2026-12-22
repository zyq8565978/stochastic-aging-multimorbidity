"""Restricted years. Only propagate and summarize existing primary estimates.

Original and resampled initial distributions are reconstructed using the same
eligibility rule, household frame, frequency seed, and draw ordering. No fit
calls or respondent-level outputs. The exact 10-year archive is reused only
after comparison of every projected component against its saved counterpart.
"""

from src.config import BOOTSTRAP_REPS
import csv


from src.harmonization.runtime_utils import OUT, WORK, COHORTS, serial, load, dump, np
from src.harmonization.cohort_setup import setup
from src.stochastic_dynamics.dynamics_estimation import (
    NAMES,
    ENDPOINTS,
    PAIRS,
    DT,
    Chain,
    initialprob,
    generator,
    hold_kernel,
    strata,
    mapped_rates,
    combine_common,
    expm,
)
from src.stochastic_dynamics.meta_synthesis import summary


H = ["65_69", "65_75"]
FILE = "restricted_years.csv"
TARGETS = (16, 40)
assert DT == 0.25 and ENDPOINTS == ["LE", "Below", "Above"]


def backward(beta, ode, starts, m):
    """Trapezoidal rewards for both horizons, quarterly coupled state updates."""
    B = len(beta)
    chain = Chain(m)
    rates = ode.reshape(-1, 2, 3)
    sub = DT / 8
    qD, qR = np.exp(rates[:, :, 0, None] + rates[:, :, 1, None] * chain.f).transpose(1, 0, 2)
    dD, dR = np.exp(sub * rates[:, :, 2, None]).transpose(1, 0, 2)
    reward = np.column_stack([chain.f < 0.20, chain.f >= 0.20]) * DT / 2
    T, eps = hold_kernel(beta, m, DT)
    future = np.zeros((B, 7, m + 1, 4))
    for t in range(39, -1, -1):
        # During years 5 through 10 only the continuation of the long window is active.
        a = 65 + t * DT
        sl = slice(2 if t >= 16 else 0, 4)
        u = reward if t >= 16 else np.tile(reward, 2)
        D = qD * np.exp((a + 0.5 * sub) * rates[:, 0, 2, None])
        R = qR * np.exp((a + 0.5 * sub) * rates[:, 1, 2, None])
        K = mapped_rates(chain, D, R, dD, dR, 1.0, 1.0).reshape(B, 7, m + 1, m + 1)
        now = K @ (future[..., sl] + u)
        P = T[:, int(strata(a, 0)) // 4]
        future[..., sl] = (P @ now.swapaxes(1, 2)).swapaxes(1, 2) + u
    Y = np.einsum("bf,bgfr->bgr", starts, future).reshape(B, 7, 2, 2).swapaxes(1, 2)
    Y = np.concatenate((Y.sum(-1, keepdims=True), Y), axis=-1)
    assert np.isfinite(Y).all() and (Y >= 0).all() and (Y[:, 1] >= Y[:, 0] - 1.0e-11).all()
    assert np.all(Y[..., 0] <= np.array([4.0, 10.0])[None, :, None] + 1.0e-10)
    return Y, eps


def forward(beta, ode, starts, m):
    """Independent forward check for all seven point estimates; no fitted calls."""
    lookup = np.stack([expm(v / 4) for v in generator(beta)[0]])[:, :7, :7]
    F = np.arange(m + 1) / m
    S = np.eye(7)[:, :, None] * starts
    b = ode.reshape(7, 2, 3)
    out = []
    for t in range(41):
        out.append(
            np.stack(
                [S.sum((1, 2)), S[:, :, F < 0.20].sum((1, 2)), S[:, :, F >= 0.20].sum((1, 2))],
                axis=-1,
            )
        )
        if t == 40:
            break
        a = 65 + t / 4
        P = lookup[strata(a, F)]
        moved = np.einsum("gif,fij->gjf", S, P)
        Z = np.broadcast_to([0.0, 1.0], (7, m + 1, 2))
        for k in range(8):
            d, r = np.exp(
                b[:, :, 0, None] + b[:, :, 1, None] * F + b[:, :, 2, None] * (a + (k + 0.5) / 32)
            ).transpose(1, 0, 2)
            E = np.exp(-(d + r) / 32)
            Z = Z * E[..., None] + ((1.0 - E) * d / (d + r))[..., None]
        K = np.zeros((7, m + 1, m + 1))
        K[:, :, 0] = 1.0
        for j in range(m):
            prob = np.where((np.arange(m + 1) > j)[None, :], Z[..., 1], Z[..., 0])[..., None]
            K = K * (1 - prob) + np.roll(K, 1, axis=2) * prob
        S = np.einsum("gji,jik->gjk", moved, K)
    return np.stack([np.trapezoid(out[: n + 1], dx=0.25, axis=0) for n in TARGETS])


def add_error(s):
    return abs(s["LE"]["estimate"] - s["Below"]["estimate"] - s["Above"]["estimate"])


def run(c):
    assert c in COHORTS
    with np.load(OUT / "draws" / f"{c}_panel.npz", allow_pickle=False) as f:
        panel = f["beta"]
    with np.load(OUT / "draws" / f"{c}_ode.npz", allow_pickle=False) as f:
        ode = np.stack([f[k][:, :6] for k in NAMES[:7]], axis=1)
    with np.load(OUT / "draws" / f"{c}_health.npz", allow_pickle=False) as f:
        assert list(f["metrics"]) == ENDPOINTS and list(f["states"]) == NAMES[:7]
        ref = f["years"][:, list(f["horizons"]).index("65_75")]
    assert (
        panel.shape == ((BOOTSTRAP_REPS + 1), 31)
        and ode.shape == ((BOOTSTRAP_REPS + 1), 7, 6)
        and ref.shape == ((BOOTSTRAP_REPS + 1), 7, 3)
    )
    assert np.isfinite(panel).all() and np.isfinite(ode).all()
    d, v, I, *_ = setup(c)
    m = len(I)
    starts, init = initialprob(c, d, int(v.cluster.max() + 1), m, 65)
    assert (
        starts.shape == ((BOOTSTRAP_REPS + 1), m + 1)
        and (starts >= 0).all()
        and np.max(abs(starts.sum(1) - 1)) < 1.0e-12
    )
    chunks = []
    eps = 0.0
    for i in range(0, (BOOTSTRAP_REPS + 1), 42):
        ix = slice(i, i + 42)
        y, e = backward(panel[ix], ode[ix], starts[ix], m)
        chunks.append(y)
        eps = max(eps, e)
    yrs = np.concatenate(chunks)
    fwd = forward(panel[0], ode[0], starts[0], m)
    err10 = float(np.max(abs(yrs[:, 1] - ref)))
    errf = float(np.max(abs(fwd - yrs[0])))
    assert err10 < 1.0e-10 and errf < 1.0e-10
    yrs[:, 1] = ref
    erradd = float(np.max(abs(yrs[..., 0] - yrs[..., 1] - yrs[..., 2])))
    assert erradd < 1.0e-11

    def stats(a):
        return {name: summary(a[:, j]) for j, name in enumerate(ENDPOINTS)}

    years = {}
    diff = {}
    for t, h in enumerate(H):
        years[h] = {g: stats(yrs[:, t, j]) for j, g in enumerate(NAMES[:7])}
        diff[h] = {NAMES[j] + "_" + NAMES[k]: stats(yrs[:, t, j] - yrs[:, t, k]) for j, k in PAIRS}
    # Dependence between the two windows is quantified using the identical draw order.
    below = {name: yrs[:, :, i, 1] for i, name in enumerate(NAMES[:7])}
    below.update({NAMES[i] + "_" + NAMES[j]: yrs[:, :, i, 1] - yrs[:, :, j, 1] for i, j in PAIRS})
    paired = {
        g: dict(correlation=np.corrcoef(a[1:].T)[0, 1], covariance=np.cov(a[1:].T, ddof=1)[0, 1])
        for g, a in below.items()
    }
    for key, a in below.items():
        v = np.cov(a[1:].T, ddof=1)
        assert (
            abs(np.var(a[1:, 1] - a[1:, 0], ddof=1) - (v[0, 0] + v[1, 1] - 2 * v[1, 0])) < 1.0e-11
        )
    record = serial(
        dict(
            years=years,
            year_diff=diff,
            initial=init,
            paired=paired,
            qa=dict(
                joint_draws=BOOTSTRAP_REPS,
                finite_draws=BOOTSTRAP_REPS,
                ten_year_archive_error=err10,
                forward_error=errf,
                additivity_error=erradd,
                mass_error=eps,
            ),
        )
    )
    dump(WORK / f"{c}_years.json", record)
    print(c, "Projections checked", err10, errf, flush=True)
    return record


def rows_for(c, r):
    for sec in ["years", "year_diff"]:
        for name in r[sec][H[0]]:
            row = dict(cohort=c, section=sec, group=name, unit="years", threshold="f < 0.20")
            for key in ENDPOINTS[1:] + ENDPOINTS[:1]:
                for h in H:
                    obj = r[sec][h][name][key]
                    q = key + "_" + h
                    row[q] = obj["estimate"]
                    row[q + "_lo"], row[q + "_hi"] = obj["ci95"]
            for h in H:
                obj = r[sec][h][name]["Below"]
                row["paired_valid_" + h] = obj.get("valid")
                row["k_" + h] = obj.get("k")
                for cohort in COHORTS:
                    row["w_" + cohort + "_" + h] = obj.get("weights", {}).get(cohort)
            row["paired_Below_correlation"] = r.get("paired", {}).get(name, {}).get("correlation")
            for h in H:
                for key in ["Below", "Above", "LE"]:
                    obj = r[sec][h][name][key]
                    q = key + "_" + h
                    for field in ["se", "p", "I2", "tau2", "used_scale"]:
                        row[q + "_" + field] = obj.get(field)
                    row[q + "_PI_lo"], row[q + "_PI_hi"] = obj.get("prediction") or [None, None]
                    for what in ["HKSJ", "DL", "HKSJ_shared"]:
                        sub = obj.get(what, {})
                        row[q + "_" + what] = sub.get("estimate")
                        row[q + "_" + what + "_lo"], row[q + "_" + what + "_hi"] = sub.get(
                            "ci95"
                        ) or [None, None]
            yield row


def collect():
    data = {c: load(WORK / f"{c}_years.json") for c in COHORTS}
    old = load(OUT / "dynamics.json")
    enrolled = old["dynamic_meta"]["included"]
    from src.config import InputError

    if len(enrolled) < 2:
        raise InputError(
            "Fewer than two cohorts passed holdout calibration. Restricted survival years cannot be pooled."
        )
    if not set(enrolled).issubset(data):
        raise InputError("Cohort set does not match fitted dynamics.")
    primary = {}
    errors = []
    delta = []
    weights = []
    for sec in ["years", "year_diff"]:
        primary[sec] = {}
        for h in H:
            primary[sec][h] = {}
            for g in data[enrolled[0]][sec][h]:
                part = {c: data[c][sec][h][g] for c in enrolled}
                pooled = combine_common(part)
                primary[sec][h][g] = pooled
                errors.extend(add_error(q) for q in [*part.values(), pooled])
                w = pooled["Below"]["weights"]
                assert abs(sum(w.values()) - 1) < 1.0e-12 and min(w.values()) > 0
                assert all(pooled[key]["weights"] == w for key in ENDPOINTS)
                assert all(
                    a[k]["valid"] == BOOTSTRAP_REPS for a in part.values() for k in ENDPOINTS
                )
                if h == "65_75":
                    ref = old["dynamic_meta"]["primary"][sec][h][g]
                    for k in ENDPOINTS:
                        delta.extend(
                            np.abs(
                                np.array([pooled[k]["estimate"], *pooled[k]["ci95"]])
                                - np.array([ref[k]["estimate"], *ref[k]["ci95"]])
                            )
                        )
                    weights.extend(abs(w[c] - ref["Below"]["weights"][c]) for c in enrolled)
    assert max(errors) < 1.0e-10 and max(delta) < 1.0e-10 and max(weights) < 1.0e-10
    for c, v in data.items():
        ref = old["dynamic"][c]["initial"]["65"]
        assert (
            v["initial"]["people"] == ref["people"]
            and abs(v["initial"]["avg_f"] - ref["avg_f"]) < 1.0e-12
        )
    qa = {key: max(v["qa"][key] for v in data.values()) for key in data[enrolled[0]]["qa"]}
    qa.update(
        max_additivity=max(errors),
        ten_year_pooled_error=max(delta),
        ten_year_weight_error=max(weights),
        weights_shared=True,
        refitted=False,
        old_initial_matched=True,
    )
    rows = []
    for c, r in list(data.items()) + [("REML_mHK_primary", primary)]:
        rows.extend(rows_for(c, r))
    assert len(rows) == (len(data) + 1) * (len(NAMES) - 1 + len(PAIRS))
    with (OUT / "tables" / FILE).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = serial(
        dict(
            cohorts=data,
            primary=primary,
            included=enrolled,
            qa=qa,
            table=FILE,
            method="65→69 and 65→75. Common baseline f from first eligible visit at age [65,70). Re-propagated existing joint panel and ODE draws with the same resampled households and start distribution. Paired contrasts within each cohort. For each horizon and group or contrast the Below REML weights apply to all three components. Intervals are marginal.",
        )
    )
    dump(WORK / "combined_years.json", result)
    print("Years verified", result["qa"], flush=True)
    return result
