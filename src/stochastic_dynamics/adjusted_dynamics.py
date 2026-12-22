"""Conditional integrated intensity + rate-scale standardization within ≥2 conditions."""

import numpy as np
import pandas as pd
from src.harmonization.cohort_setup import CORE, morbidity, setup
from src.harmonization.runtime_utils import N, WORK, describe, dump, seed
from src.stochastic_dynamics.ode_model import precondition, weights
from src.stochastic_dynamics.ode_engines import B, DRAWS, numerical, solve_model
from src.stochastic_dynamics.embedded import Block


def fit(c, d, n, tag):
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
    labels = list(X)
    slopes = labels[:5]
    cluster = s.cluster.to_numpy(int)
    Q = X.to_numpy().astype(int) @ (1 << np.arange(len(labels)))
    _, idx, codes = np.unique(Q, return_index=True, return_inverse=True)
    codes = codes.ravel()
    distinct = X.to_numpy()[idx]
    m = len(distinct)
    bc = np.zeros((B + 1, m))
    bc[0] = np.bincount(codes, minlength=m)
    for i in range(B):
        bc[i + 1] = np.bincount(codes, weights=weights(seed(c), i, n)[cluster], minlength=m)
    bc /= bc.sum(1)[:, None]
    out = {}
    qc = {}
    spec = {}
    rates = {}
    delta = {}
    for kind, key in enumerate(["D", "R", "h"]):
        piece = Block(s, kind, X, slopes)
        keep = [labels.index(k) for k in piece.labels]

        def obj(b):
            if np.max(abs(b)) > 55:
                return 1.0e10 + b @ b, 2 * b
            val, grad = piece(b)
            return -val / len(s), -grad / len(s)

        piece.set(np.ones(len(s)))
        r, ok = solve_model(obj, piece.initial)
        if not ok:
            r, ok = solve_model(obj, piece.initial, precondition(obj, piece.initial))
        assert ok
        err = numerical(obj, r.x)
        assert err < 1e-7
        H = precondition(obj, r.x)
        arr = np.full((B + 1, len(r.x)), np.nan)
        arr[0] = r.x
        norms = []
        for i in range(B):
            piece.set(weights(seed(c), i, n)[cluster])
            b, ok = solve_model(obj, r.x, H, True)
            if ok:
                arr[i + 1] = b.x
                norms.append(max(abs(b.jac)))
        qc[key] = dict(
            point_converged=True,
            requested=B,
            successful=len(norms),
            gradient_error=err,
            gradient_max=max(abs(r.jac)),
            bootstrap_gradient_max=max(norms),
            rate=len(norms) / B,
            **describe(s),
        )
        spec[key] = dict(intercepts=piece.labels, slopes=piece.slopes)
        out["beta_" + key] = arr
        raw = piece.transform(arr)
        for j, name in enumerate(CORE[1:] + ["edu1", "edu23"]):
            Z = distinct.copy()
            if j <= 3:
                Z[:, 1:4] = 0.0
                if j > 0:
                    Z[:, j] = 1.0
            else:
                Z[:, 4] = float(j == 4)
            Z = Z[:, keep]
            lp = arr[:, : piece.p] @ Z.T
            mult = np.exp(lp) * bc
            intensity = mult.sum(1)
            log_df = np.sum(mult * (raw[:, :, 1] @ Z.T), axis=1) / intensity
            out[name + "__" + key + "70"] = intensity
            if kind < 2:
                delta[name] = delta.get(name, 0) + (1 if kind == 0 else -1) * log_df
    for g, a in delta.items():
        out[g + "__delta_f"] = a
        out[g + "__v70"] = 0.8 * out[g + "__D70"] - 0.2 * out[g + "__R70"]
    return out, dict(
        qc=qc,
        labels=spec,
        distribution={
            name: N(w.sum())
            for name, w in [
                ("two", s.disease_n.eq(2)),
                ("three", s.disease_n.eq(3)),
                ("four_plus", s.disease_n.ge(4)),
            ]
        },
    )


def run(c):
    d, v, *_ = setup(c)
    n = int(v.cluster.max() + 1)
    out = {}
    meta = {}
    for tag in ["state", "state_unstrat"]:
        raw, meta[tag] = fit(c, d, n, tag)
        out.update({tag + "__" + k: x for k, x in raw.items()})
    np.savez_compressed(DRAWS / f"{c}_adjust.npz", **out)
    dump(WORK / f"{c}_adjust_qc.json", meta)
