"""Observed recovery and cross-instrument agreement in the dynamics risk set."""

import numpy as np
from scipy.sparse import csr_matrix

from src.config import BOOTSTRAP_REPS
from src.harmonization.runtime_utils import N, describe, seed
from src.harmonization.cohort_setup import setup, masks, PRIMARY
from src.harmonization.multimorbidity_design import _aux, _norm

from .ode_model import weights
from .meta_synthesis import summary


def _resample(x, c, n):
    """Apply the same family draw to every component of a summary vector."""
    observed = np.asarray(x.sum(axis=1)).ravel()
    return np.stack([observed] + [x @ weights(seed(c), i, n) for i in range(BOOTSTRAP_REPS)])


def _cognition(visits, frame, n):
    """Concordance of recall with the two alternative CHARLS instruments."""
    raw = _aux("charls", visits)
    eligible = visits.index.isin(frame.index)
    reference = visits.cog_positive.to_numpy()
    result = {}
    for column in ("total_cognition", "z_cog29"):
        other, _, norms = _norm(
            raw[column].to_numpy(float),
            visits.age.to_numpy(float),
            visits.edu.to_numpy(float),
            visits,
            eligible,
            False,
        )
        valid = eligible & np.isfinite(reference + other)
        counts = np.array(
            [
                np.bincount(visits.cluster[valid & (reference == a) & (other == b)], minlength=n)
                for a, b in [(1, 1), (1, 0), (0, 1), (0, 0)]
            ]
        )
        both, recall, alt, neither = _resample(counts, "charls", n).T
        total = both + recall + alt + neither
        agreement = (both + neither) / total
        expected = (
            (both + recall) * (both + alt) + (recall + neither) * (alt + neither)
        ) / total**2
        result[column] = dict(
            ref=norms,
            cells=dict(
                zip(
                    ("both_positive", "recall_only", "other_only", "both_negative"),
                    map(N, counts.sum(axis=1)),
                )
            ),
            PPA=summary(2 * both / (2 * both + recall + alt)),
            positive_ref_recall=summary(both / (both + recall)),
            kappa=summary((agreement - expected) / (1 - expected)),
            agreement=summary(agreement),
        )
    return result


def observed_recovery(c):
    d, v, *_ = setup(c)
    n = int(v.cluster.max() + 1)
    alive = d.loc[~d.dead & d.f.between(0.20, 0.50) & d.end_f.notna()]
    groups = masks(alive)
    empirical = {}
    for group in PRIMARY + ["PP", "PC"]:
        sample = alive.loc[groups[group]]
        if sample.pid.nunique() < 10:
            continue
        cluster = sample.cluster.to_numpy()
        gap = sample.dt.to_numpy()
        event = sample.n10.gt(0).to_numpy()
        components = [
            np.ones(len(sample)),
            (sample.f - sample.end_f) / sample.dt,
            event,
            gap,
            event * gap,
            (~event) * gap,
        ]
        aggregate = np.stack([np.bincount(cluster, weights=x, minlength=n) for x in components])
        draws = _resample(aggregate, c, n)
        result = dict(
            **describe(sample),
            speed=summary(draws[:, 1] / draws[:, 0]),
            at_least_one=N(event.sum()),
            annual_events_per_interval_year=summary(draws[:, 2] / draws[:, 3]),
        )
        if min(event.sum(), (~event).sum()) >= 10:
            # Solve the score equation for a constant event intensity with
            # unequal, discretely observed follow-up durations.
            length, index = np.unique(gap[event], return_inverse=True)
            frequencies = csr_matrix(
                (np.ones(event.sum()), (index.ravel(), cluster[event])), shape=(len(length), n)
            )
            h = _resample(frequencies, c, n)
            lo = np.zeros(len(draws))
            hi = np.full(len(draws), 50.0)
            for _ in range(48):
                mid = (lo + hi) / 2
                positive = (h * (length / np.expm1(mid[:, None] * length))).sum(axis=1) > draws[
                    :, 5
                ]
                lo = np.where(positive, mid, lo)
                hi = np.where(positive, hi, mid)
            result["annual_prob"] = summary(1 - np.exp(-mid))
            result["visit_prob"] = summary(draws[:, 2] / draws[:, 0])
        empirical[group] = result
    result = dict(
        design=d.attrs["info"],
        states={g: describe(s) for g, s in d.groupby("state")},
        empirical=empirical,
    )
    if c == "charls":
        result["C_only"] = _cognition(v, d, n)
    return result
