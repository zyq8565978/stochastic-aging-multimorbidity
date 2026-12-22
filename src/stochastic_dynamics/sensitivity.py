import numpy as np
from src.harmonization.cohort_setup import CORE, PRIMARY, masks, setup
from src.harmonization.runtime_utils import WORK, dump
from src.stochastic_dynamics.ode_engines import DRAWS, one
from src.harmonization.panel_builder import FUNC


def equal_domains(d, I, Y):
    ans = d.copy()
    cts = ["n00", "n01", "n11", "n10"]
    ans[cts] = 0.0
    f = np.zeros(len(ans))
    ok = np.ones(len(ans), bool)
    idx = d.index.to_numpy()
    alive = ~d.dead.to_numpy()
    for i in range(3):
        domain = [I.index(k) for k in FUNC[5 * i : 5 * i + 5] if k in I]
        L = Y[idx][:, domain]
        R = Y[(idx + 1) % len(Y)][:, domain]
        n = np.isfinite(L).sum(axis=1)
        common = np.isfinite(L + R).sum(1)
        ok &= (n > 0) & (~alive | (common > 0))
        f += np.nansum(L, 1) / np.maximum(n, 1) / 3
        for a, b in [(0, 0), (0, 1), (1, 1), (1, 0)]:
            ans[f"n{a}{b}"] += (
                ((L == a) & (R == b)).sum(axis=1) * alive * len(I) / 3 / np.maximum(common, 1)
            )
    ans.f = f
    return ans.loc[ok]


def run(c):
    d, v, I, Y, death, o = setup(c)
    n = int(v.cluster.max() + 1)
    configs = {
        "equal": (equal_domains(d, I, Y), CORE + ["PP", "G0", "PC"], "ode"),
        "unstrat": (d.assign(state=d.state_unstrat), CORE, "ode"),
        "low": (d, ["S0_iso", "PP_1", "PC_1", "P1_both", "P0_both"], "integral"),
    }
    if c == "elsa":
        configs["same_window"] = (d.loc[d.w < 6], PRIMARY, "ode")
    qc = {}
    draw = {}
    for mode, (s, groups, kind) in configs.items():
        M = masks(s)
        qc[mode] = {}
        for g in groups:
            z, q = one(c, s.loc[M[g]], kind, n)
            qc[mode][g] = q
            if z is not None:
                draw[mode + "__" + g] = z
    np.savez_compressed(DRAWS / f"{c}_sensitivity.npz", **draw)
    dump(WORK / f"{c}_sensitivity_qc.json", qc)


def review(c):
    d, v, I, Y, death, o = setup(c)
    n = int(v.cluster.max() + 1)
    s = d.copy()
    L = Y[d.index, :5]
    R = Y[(d.index + 1) % len(Y), :5]
    s.f = np.nanmean(L, 1)
    for i, j in [(0, 1), (1, 0), (1, 1), (0, 0)]:
        s[f"n{i}{j}"] = ((L == i) & (R == j)).sum(1) * (~s.dead)
    s = s.loc[(np.isfinite(L).sum(1) >= 4) & (s.dead | (s.n00 + s.n11 + s.n01 + s.n10 > 0))]
    qc = {}
    arr = {}
    grid = {}
    groups = masks(s)
    groups["G1_orig"] = s.group.eq(3)
    for g in ["PP", "G0", "PC", "G1_orig"] + CORE:
        a, qc[g] = one(c, s.loc[groups[g]], "integral", n)
        if a is not None:
            arr[g] = a
    eq = equal_domains(d, I, Y)
    arr["equal_G1_orig"], qc["equal_G1_orig"] = one(c, eq.loc[eq.group.eq(3)], "ode", n)
    groups = masks(d)
    with np.load(DRAWS / f"{c}_ode.npz") as core:
        for g in PRIMARY:
            a, q = one(c, d.loc[groups[g]], "ode", n, 0, steps=16)
            first = core[g][0]
            grid[g] = dict(
                qc=q,
                delta_f_16=a[0, 1] - a[0, 4],
                change_16_vs_8=(a[0, 1] - a[0, 4]) - (first[1] - first[4]),
            )
    np.savez_compressed(DRAWS / f"{c}_badl.npz", **arr)
    dump(WORK / f"{c}_badl_qc.json", dict(qc=qc, grid=grid))
